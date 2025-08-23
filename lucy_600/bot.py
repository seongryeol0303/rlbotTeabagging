from typing import Callable

from rlbot.flat import BallAnchor, ControllerState, GamePacket
from rlbot.managers import Bot
from rlbot_flatbuffers import CarAnchor

from util.ball_prediction_analysis import find_slice_at_time
from util.boost_pad_tracker import BoostPadTracker
from util.drive import steer_toward_target
from util.sequence import ControlStep, Sequence
from util.vec import Vec3

from actor.actor import AuxACAttnPolicy
from obs_builder import LucyObsBuilder
from action_parser import KBMAction

from actor.models.perceiver import PerceiverNet

import torch as th
import numpy as np


def array_to_controller_state(action: np.ndarray) -> ControllerState:
    """
    Converts a Vec3 to a ControllerState.
    :param arr: The Vec3 to convert.
    :return: A ControllerState with the values from the Vec3.
    """

    return ControllerState(
        throttle=action[0],
        steer=action[1],
        pitch=action[2],
        yaw=action[3],
        roll=action[4],
        jump=action[5] == 1,
        boost=action[6] == 1,
        handbrake=action[7] == 1,
    )


class MyBot(Bot):
    active_sequence: Sequence | None = None
    boost_pad_tracker = BoostPadTracker()

    def initialize(self):
        print(f"{self.index} - {self.team} - {self.name} - I AM LUCY 550 OBS...")

        self.device = "cpu"  # "cuda" if th.cuda.is_available() else "cpu"

        # Set up information about the boost pads now that the game is active and the info is available
        self.boost_pad_tracker.initialize_boosts(self.field_info)

        self.skip_frame = 8
        self.frame = 0

        self.action_stacking = 5
        self.obs_builder = LucyObsBuilder(self.index, self.action_stacking)
        self.action_parser = KBMAction()
        self.previous_action = self.obs_builder.default_action.copy()

        observation_space = self.obs_builder.get_obs_space()
        self.obs_shape = observation_space.shape
        kwargs = dict(
            network_classes=PerceiverNet,
            net_arch=[
                dict(
                    # minus one for the key padding mask
                    query_dims=observation_space.shape[-1] - 1,
                    # minus the stack for the previous actions
                    kv_dims=observation_space.shape[-1] - 1 - (self.action_stacking * 8),
                    # the rest is default arguments
                )
            ]
            * 2,  # *2 because actor and critic will share the same architecture
            action_stack_size=self.action_stacking,
            use_rp=True,
            use_sr=True,
            rp_seq_len=20,
        )

        self.network = AuxACAttnPolicy(
            observation_space,
            self.action_parser.get_action_space(),
            lr_schedule=lambda _: 1e-4,
            **kwargs,
        ).to(self.device)

        self.network.load_state_dict(
            th.load("start_model.pth", map_location=self.device),
        )

        self.do_action = None
        self.tick = 0

    def get_output(self, packet: GamePacket) -> ControllerState:
        """
        This function will be called by the framework many times per second. This is where you can
        see the motion of the ball, etc. and return controls to drive your car.
        """

        # Keep our boost pad info updated with which pads are currently active
        self.boost_pad_tracker.update_boost_status(packet)

        if len(packet.balls) == 0:
            # If there are no balls current in the game (likely due to being in a replay), skip this tick.
            return ControllerState()
        # we can now assume there's at least one ball in the match

        delta = packet.match_info.frame_num - self.frame
        self.tick += delta
        self.frame = packet.match_info.frame_num

        obs = th.tensor(self.obs_builder.build_obs(packet, self.previous_action)).reshape(-1, *self.obs_shape).to(self.device)
        # if self.index == 0:
        #     print(obs)

        if self.tick < self.skip_frame and self.do_action is not None:
            # Skip this frame
            return self.do_action

        self.tick = 0

        with th.no_grad():
            action, *_ = self.network.predict(obs, deterministic=True)

        self.previous_action = self.action_parser.parse_actions(action.flatten(), None)[0]

        self.do_action = array_to_controller_state(self.previous_action)

        return self.do_action


if __name__ == "__main__":
    # Connect to RLBot and run
    # Having the agent id here allows for easier development,
    # as otherwise the RLBOT_AGENT_ID environment variable must be set.
    print("Starting MyBot...")
    MyBot("rlbot_community/python_example").run()
