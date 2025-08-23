from typing import Any, Tuple

import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from typing import Optional

import numpy as np
import torch
from torch.nn.init import xavier_uniform_

from earl_pytorch import EARLPerceiver, ControlsPredictorDiscrete
from torch import nn
from torch.nn import Linear, Sequential, ReLU

from earl_pytorch.util.util import mlp
# from training.parser import NectoAction
from abc import ABC, abstractmethod

from torch import nn
import torch as th

class Policy(nn.Module, ABC):
    def __init__(self, deterministic=False):
        super().__init__()
        self.deterministic = deterministic

    @abstractmethod
    def forward(self, *args, **kwargs): raise NotImplementedError

    @abstractmethod
    def get_action_distribution(self, obs): raise NotImplementedError

    @staticmethod
    @abstractmethod
    def sample_action(distribution, deterministic=None): raise NotImplementedError

    @staticmethod
    @abstractmethod
    def log_prob(distribution, selected_action): raise NotImplementedError

    @staticmethod
    @abstractmethod
    def entropy(distribution, selected_action): raise NotImplementedError

    @abstractmethod
    def env_compatible(self, action): raise NotImplementedError


class DiscretePolicy(Policy):
    def __init__(self, net: nn.Module, shape: Tuple[int, ...] = (3,) * 5 + (2,) * 3, deterministic=False):
        super().__init__(deterministic)
        self.net = net
        self.shape = shape

    def forward(self, obs):
        logits = self.net(obs)
        return logits

    def get_action_distribution(self, obs):
        if isinstance(obs, np.ndarray):
            obs = th.from_numpy(obs).float()
        elif isinstance(obs, tuple):
            obs = tuple(o if isinstance(o, th.Tensor) else th.from_numpy(o).float() for o in obs)

        logits = self(obs)

        if isinstance(logits, th.Tensor):
            logits = (logits,)

        max_shape = max(self.shape)
        logits = th.stack(
            [
                l
                if l.shape[-1] == max_shape
                else F.pad(l, pad=(0, max_shape - l.shape[-1]), value=float("-inf"))
                for l in logits
            ],
            dim=1
        )

        return Categorical(logits=logits)

    def sample_action(
            self,
            distribution: Categorical,
            deterministic=None
    ):
        if deterministic is None:
            deterministic = self.deterministic
        if deterministic:
            action_indices = th.argmax(distribution.logits, dim=-1)
        else:
            action_indices = distribution.sample()

        return action_indices

    def log_prob(self, distribution: Categorical, selected_action):
        log_prob = distribution.log_prob(selected_action).sum(dim=-1)
        return log_prob

    def entropy(self, distribution: Categorical, selected_action):
        entropy = distribution.entropy().sum(dim=-1)
        return entropy

    def env_compatible(self, action):
        if isinstance(action, th.Tensor):
            action = action.numpy()
        return action


def _parse_bin(b, endpoint=True):
    if isinstance(b, int):
        b = np.linspace(-1, 1, b, endpoint=endpoint)
    else:
        b = np.array(b)
    return b


def _subdivide(lo, hi, depth=0):
    # Add points to a grid of size [lo, hi] x [lo, hi]
    # alternating between square and diamond steps as in the diamond-square algorithm
    # Basically, if we have:
    # •   •   •
    #
    # •   •   •
    #
    # •   •   •
    # then we add points to the grid like this:
    # •   •   •
    #   •   •
    # •   •   •
    #   •   •
    # •   •   •
    # and then like this:
    # • • • • •
    # • • • • •
    # • • • • •
    # • • • • •
    # • • • • •
    # instead of going straight from the first grid to the third grid
    if depth < 0:
        return
    # Square step
    count = 1 + 2 ** (depth // 2)
    bins, delta = np.linspace(lo, hi, count, retstep=True)
    for nx in bins:
        for ny in bins:
            yield nx, ny
    # Diamond step, just shift the square step diagonally and ignore those that exceed hi
    if depth % 2 == 1:
        bins = bins[:-1] + delta / 2
        for nx in bins:
            for ny in bins:
                yield nx, ny



class ControlsPredictorDot(nn.Module):
    def __init__(self, in_features, features=32, layers=1, actions=None):
        super().__init__()
        if actions is None:
            self.actions = torch.from_numpy(Agent.make_lookup_table()).float()
        else:
            self.actions = torch.from_numpy(actions).float()
        self.net = mlp(8, in_features, layers, features)  # Default 8->256->32
        self.emb_convertor = nn.Linear(in_features, features)

    def forward(self, player_emb: torch.Tensor, actions: Optional[torch.Tensor] = None):
        if actions is None:
            actions = self.actions
        player_emb = self.emb_convertor(player_emb)
        act_emb = self.net(actions.to(player_emb.device))

        if act_emb.ndim == 2:
            return torch.einsum("ad,bpd->bpa", act_emb, player_emb)

        return torch.einsum("bad,bpd->bpa", act_emb, player_emb)

def get_actor():
    split = (90,)
    return DiscretePolicy(
        Necto(EARLPerceiver(256, 4, 8, 1, query_features=33, key_value_features=25 + 30, return_weights=True), ControlsPredictorDot(256)), split
    )

class Necto(nn.Module):  # Wraps earl + an output and takes only a single input
    def __init__(self, earl, output):
        super().__init__()
        self.earl = earl
        self.relu = ReLU()
        self.output = output
        self._reset_parameters()

    def _reset_parameters(self):
        r"""Initiate parameters in the transformer model. Taken from PyTorch Transformer impl"""
        for p in self.parameters():
            if p.dim() > 1:
                xavier_uniform_(p)

    def forward(self, inp):
        q, kv, m = inp
        res = self.earl(q, kv, m)
        weights = None
        if isinstance(res, tuple):
            res, weights = res
        res = self.output(self.relu(res))
        if isinstance(res, tuple):
            res = tuple(r[:, 0, :] for r in res)
        else:
            res = res[:, 0, :]
        if weights is None:
            return res
        return res, weights

class Agent:
    def __init__(self):
        cur_dir = os.path.dirname(os.path.realpath(__file__))
        # with open(os.path.join(cur_dir, "nexto-model.pt"), 'rb') as f:
        #     self.actor = torch.jit.load(f)
        self.actor = get_actor()
        
        self.actor.load_state_dict(torch.load('checkpoint.pt', map_location='cpu')['actor_state_dict'])
        torch.set_num_threads(1)
        self._lookup_table = self.make_lookup_table()
        self.state = None

    @staticmethod
    def make_lookup_table(throttle_bins: Any = 3,
                          steer_bins: Any = 3,
                          torque_subdivisions: Any = 2,
                          flip_bins: Any = 8,
                          include_stalls: bool = False):
        # Parse bins
        throttle_bins = _parse_bin(throttle_bins)
        steer_bins = _parse_bin(steer_bins)
        flip_bins = (_parse_bin(flip_bins,
                                endpoint=False) + 1) * np.pi  # Split a circle into equal segments in [0, 2pi)
        if isinstance(torque_subdivisions, int):
            torque_face = np.array([
                [x, y]
                for x, y in _subdivide(-1, 1, torque_subdivisions)
            ])
        else:
            if isinstance(torque_subdivisions, np.ndarray) and torque_subdivisions.ndim == 2:
                torque_face = torque_subdivisions
            else:
                torque_subdivisions = _parse_bin(torque_subdivisions)
                torque_face = np.array([
                    [x, y]
                    for x in torque_subdivisions
                    for y in torque_subdivisions
                ])

        actions = []

        # Ground
        pitch = roll = jump = 0
        for throttle in throttle_bins:
            for steer in steer_bins:
                for boost in (0, 1):
                    for handbrake in (0, 1):
                        if boost == 1 and throttle != 1:
                            continue
                        yaw = steer
                        actions.append([throttle, steer, pitch, yaw, roll, jump, boost, handbrake])

        # Aerial
        jump = handbrake = 0
        points = np.array([
            np.insert(p, i, side)
            for i in range(3)  # Determines which axis we select faces from
            for side in (-1, 1)  # Determines which side we select
            for p in torque_face  # Selects where we are on the face
        ])
        points = np.unique(points, axis=0)  # Remove duplicates (corners and edges of the cube)
        for p in points:
            pitch, yaw, roll = p.tolist()
            if pitch == roll == 0 and np.isclose(yaw, steer_bins).any():
                continue  # Duplicate with ground
            for boost in (0, 1):
                throttle = boost
                steer = yaw
                actions.append([throttle, steer, pitch, yaw, roll, jump, boost, handbrake])

        # Flips and jumps
        jump = handbrake = 1  # Enable handbrake for potential wavedashes
        yaw = steer = 0  # Only need roll for sideflip
        angles = [np.nan] + [v for v in flip_bins]
        for angle in angles:
            if np.isnan(angle):
                pitch = roll = 0  # Empty jump
            else:
                pitch = np.sin(angle)
                roll = np.cos(angle)
                # Project to square of diameter 2 because why not
                magnitude = max(abs(pitch), abs(roll))
                pitch /= magnitude
                roll /= magnitude
            for boost in (0, 1):
                throttle = boost
                actions.append([throttle, steer, pitch, yaw, roll, jump, boost, handbrake])
        if include_stalls:
            # Add actions for stalling
            actions.append([0, 0, 0, 1, -1, 1, 0, 1])
            actions.append([0, 0, 0, -1, 1, 1, 0, 1])

        actions = np.round(np.array(actions), 3)  # Convert to numpy and remove floating point errors
        assert len(np.unique(actions, axis=0)) == len(actions), 'Duplicate actions found'

        return actions

    def act(self, state, beta):
        state = tuple(torch.from_numpy(s).float() for s in state)

        with torch.no_grad():
            out, weights = self.actor.net(state)
        self.state = state

        out = (out,)
        max_shape = max(o.shape[-1] for o in out)
        logits = torch.stack(
            [
                l
                if l.shape[-1] == max_shape
                else F.pad(l, pad=(0, max_shape - l.shape[-1]), value=float("-inf"))
                for l in out
            ],
            dim=1
        )

        # beta = 0.5
        if beta == 1:
            actions = np.argmax(logits, axis=-1)
        elif beta == -1:
            actions = np.argmin(logits, axis=-1)
        else:
            if beta == 0:
                logits[torch.isfinite(logits)] = 0
            else:
                logits *= math.log((beta + 1) / (1 - beta), 3)
            dist = Categorical(logits=logits)
            actions = dist.sample()

        # print(Categorical(logits=logits).sample())
        parsed = self._lookup_table[actions.numpy().item()]

        return parsed, weights