from collections import Counter
from typing import Any, Dict, List

import numpy as np

# from rlgym_compat.common_values import BLUE_TEAM, ORANGE_TEAM
# from rlgym_compat.game_state import GameState, PlayerData

from rlbot.flat import GamePacket, AirState
from rlbot.flat import BoostPad

BOOST_LOCATIONS = (
    (0.0, -4240.0, 70.0),
    (-1792.0, -4184.0, 70.0),
    (1792.0, -4184.0, 70.0),
    (-3072.0, -4096.0, 73.0),
    (3072.0, -4096.0, 73.0),
    (-940.0, -3308.0, 70.0),
    (940.0, -3308.0, 70.0),
    (0.0, -2816.0, 70.0),
    (-3584.0, -2484.0, 70.0),
    (3584.0, -2484.0, 70.0),
    (-1788.0, -2300.0, 70.0),
    (1788.0, -2300.0, 70.0),
    (-2048.0, -1036.0, 70.0),
    (0.0, -1024.0, 70.0),
    (2048.0, -1036.0, 70.0),
    (-3584.0, 0.0, 73.0),
    (-1024.0, 0.0, 70.0),
    (1024.0, 0.0, 70.0),
    (3584.0, 0.0, 73.0),
    (-2048.0, 1036.0, 70.0),
    (0.0, 1024.0, 70.0),
    (2048.0, 1036.0, 70.0),
    (-1788.0, 2300.0, 70.0),
    (1788.0, 2300.0, 70.0),
    (-3584.0, 2484.0, 70.0),
    (3584.0, 2484.0, 70.0),
    (0.0, 2816.0, 70.0),
    (-940.0, 3310.0, 70.0),
    (940.0, 3308.0, 70.0),
    (-3072.0, 4096.0, 73.0),
    (3072.0, 4096.0, 73.0),
    (-1792.0, 4184.0, 70.0),
    (1792.0, 4184.0, 70.0),
    (0.0, 4240.0, 70.0),
)


def euler_to_rotation(pyr: np.ndarray) -> np.ndarray:
    """
    Converts Euler angles to a rotation.

    :param pyr: A numpy array of size 3 representing the pitch, yaw, and roll angles.

    :return: A numpy array of size 3x3 representing the rotation matrix.
    """
    cp, cy, cr = np.cos(pyr)
    sp, sy, sr = np.sin(pyr)

    theta = np.zeros((3, 3))

    # front
    theta[0, 0] = cp * cy
    theta[1, 0] = cp * sy
    theta[2, 0] = sp

    # left
    theta[0, 1] = cy * sp * sr - cr * sy
    theta[1, 1] = sy * sp * sr + cr * cy
    theta[2, 1] = -cp * sr

    # up
    theta[0, 2] = -cr * cy * sp - sr * sy
    theta[1, 2] = -cr * sy * sp + sr * cy
    theta[2, 2] = cp * cr

    return theta


def rotation_to_quaternion(m: np.ndarray) -> np.ndarray:
    trace = np.trace(m)
    q = np.zeros(4)

    if trace > 0:
        s = (trace + 1) ** 0.5
        q[0] = s * 0.5
        s = 0.5 / s
        q[1] = (m[2, 1] - m[1, 2]) * s
        q[2] = (m[0, 2] - m[2, 0]) * s
        q[3] = (m[1, 0] - m[0, 1]) * s
    else:
        if m[0, 0] >= m[1, 1] and m[0, 0] >= m[2, 2]:
            s = (1 + m[0, 0] - m[1, 1] - m[2, 2]) ** 0.5
            inv_s = 0.5 / s
            q[1] = 0.5 * s
            q[2] = (m[1, 0] + m[0, 1]) * inv_s
            q[3] = (m[2, 0] + m[0, 2]) * inv_s
            q[0] = (m[2, 1] - m[1, 2]) * inv_s
        elif m[1, 1] > m[2, 2]:
            s = (1 + m[1, 1] - m[0, 0] - m[2, 2]) ** 0.5
            inv_s = 0.5 / s
            q[1] = (m[0, 1] + m[1, 0]) * inv_s
            q[2] = 0.5 * s
            q[3] = (m[1, 2] + m[2, 1]) * inv_s
            q[0] = (m[0, 2] - m[2, 0]) * inv_s
        else:
            s = (1 + m[2, 2] - m[0, 0] - m[1, 1]) ** 0.5
            inv_s = 0.5 / s
            q[1] = (m[0, 2] + m[2, 0]) * inv_s
            q[2] = (m[1, 2] + m[2, 1]) * inv_s
            q[3] = 0.5 * s
            q[0] = (m[1, 0] - m[0, 1]) * inv_s

    # q[[0, 1, 2, 3]] = q[[3, 0, 1, 2]]

    return -q


# def encode_gamestate(state: GameState):
#     state_vals = [0, state.blue_score, state.orange_score]
#     state_vals += state.boost_pads.tolist()

#     for bd in (state.ball, state.inverted_ball):
#         state_vals += bd.position.tolist()
#         state_vals += bd.linear_velocity.tolist()
#         state_vals += bd.angular_velocity.tolist()

#     for p in state.players:
#         state_vals += [p.car_id, p.team_num]
#         for cd in (p.car_data, p.inverted_car_data):
#             state_vals += cd.position.tolist()
#             state_vals += rotation_to_quaternion(cd.rotation_mtx()).tolist()
#             state_vals += cd.linear_velocity.tolist()
#             state_vals += cd.angular_velocity.tolist()
#         state_vals += [0, 0, 0, 0, 0, p.is_demoed, p.on_ground, p.ball_touched, p.has_flip, p.boost_amount]
#     return state_vals


BLUE_TEAM = 0
ORANGE_TEAM = 1

IS_SELF, IS_MATE, IS_OPP, IS_BALL, IS_BOOST = range(5)
POS = slice(5, 8)
LIN_VEL = slice(8, 11)
FW = slice(11, 14)
UP = slice(14, 17)
ANG_VEL = slice(17, 20)
BOOST, DEMO, ON_GROUND, HAS_FLIP, HAS_JUMP = range(20, 25)
ACTIONS = range(25, 33)

BOOST_PADS_LENGTH = 34
BALL_STATE_LENGTH = 18
PLAYER_CAR_STATE_LENGTH = 13
PLAYER_TERTIARY_INFO_LENGTH = 11
PLAYER_INFO_LENGTH = 2 + 2 * PLAYER_CAR_STATE_LENGTH + PLAYER_TERTIARY_INFO_LENGTH


class NextoObsBuilder:
    _boost_locations = np.array(BOOST_LOCATIONS)
    _invert = np.array([1] * 5 + [-1, -1, 1] * 5 + [1] * 5 + [1] * 30)
    _norm = np.array([1.0] * 5 + [2300] * 6 + [1] * 6 + [5.5] * 3 + [1, 10, 1, 1, 1] + [1] * 30)

    def __init__(self, n_players=None, tick_skip=8):
        super().__init__()
        self.n_players = n_players
        self.demo_timers = None
        self.boost_timers = None
        self.current_state = None
        self.current_qkv = None
        self.current_mask = None
        self.tick_skip = tick_skip

    def reset(self, initial_state: GamePacket, shared_info: Dict[str, Any]) -> None:
        self.demo_timers = np.array([max(0.0, player.demolished_timeout) for player in initial_state.players])
        self.boost_timers = np.array([boost_pad.timer for boost_pad in initial_state.boost_pads], dtype=np.float32)
        self.previous_action = np.zeros((8,), dtype=np.float32)

    @staticmethod
    def add_relative_components(q, kv):
        forward = q[..., FW]
        up = q[..., UP]
        left = np.cross(up, forward)

        pitch = np.arctan2(forward[..., 2], np.sqrt(forward[..., 0] ** 2 + forward[..., 1] ** 2))
        yaw = np.arctan2(forward[..., 1], forward[..., 0])
        roll = np.arctan2(left[..., 2], up[..., 2])

        pitch = np.expand_dims(pitch, axis=-1)
        yaw = np.expand_dims(yaw, axis=-1)
        roll = np.expand_dims(roll, axis=-1)

        cr = np.cos(roll)
        sr = np.sin(roll)
        cp = np.cos(pitch)
        sp = np.sin(pitch)
        cy = np.cos(yaw)
        sy = np.sin(yaw)

        # Each of these holds 5 values for each player for each tick
        vals = kv[..., POS.start : ANG_VEL.stop]
        vals[..., POS.start : LIN_VEL.stop] -= q[..., POS.start : LIN_VEL.stop]
        xs = vals[..., 0::3]
        ys = vals[..., 1::3]
        zs = vals[..., 2::3]

        # Rotation matrix with only yaw
        flip_relative_xs = cy * xs - sy * ys
        flip_relative_ys = sy * xs + cy * ys
        flip_relative_zs = zs

        # Now full rotation matrix
        car_relative_xs = cp * cy * xs + (sr * sp * cy - cr * sy) * ys - (cr * sp * cy + sr * sy) * zs
        car_relative_ys = cp * sy * xs + (sr * sp * sy + cr * cy) * ys - (cr * sp * sy - sr * cy) * zs
        car_relative_zs = sp * xs - cp * sr * ys + cp * cr * zs

        all_rows = np.concatenate(
            (flip_relative_xs, flip_relative_ys, flip_relative_zs, car_relative_xs, car_relative_ys, car_relative_zs), axis=-1
        )
        kv[..., ACTIONS.start :] = all_rows

    def build_obs(self, index: int, state: GamePacket, previous_action: np.ndarray) -> object:
        ball_start_index = 3 + BOOST_PADS_LENGTH
        players_start_index = ball_start_index + BALL_STATE_LENGTH
        player_length = PLAYER_INFO_LENGTH

        n_players = len(state.players)
        lim_players = n_players if self.n_players is None else self.n_players
        n_entities = lim_players + 1 + 34  # Includes player+ball+boosts

        self.boost_timers = np.array([state.boost_pads[i].timer for i in range(len(state.boost_pads))], dtype=np.float32)
        self.demo_timers = np.array([max(0.0, p.demolished_timeout) for p in state.players], dtype=np.float32)

        # SELECTORS
        sel_players = slice(0, lim_players)
        sel_ball = sel_players.stop
        sel_boosts = slice(sel_ball + 1, None)

        # MAIN ARRAYS
        q = np.zeros((n_players, 1, 1, 33))
        kv = np.zeros((n_players, 1, n_entities, 25 + 30))
        m = np.zeros((n_players, 1, n_entities))  # Mask is shared

        # BALL
        kv[:, :, sel_ball, 3] = 1
        ball = state.balls[0]

        ball_loc = ball.physics.location
        ball_vel = ball.physics.velocity
        ball_ang = ball.physics.angular_velocity

        kv[:, :, sel_ball, np.r_[POS, LIN_VEL, ANG_VEL]] = np.concatenate(
            [
                np.array([ball_loc.x, ball_loc.y, ball_loc.z]),
                np.array([ball_vel.x, ball_vel.y, ball_vel.z]),
                np.array([ball_ang.x, ball_ang.y, ball_ang.z]),
            ],
        )

        # BOOSTS
        # big_boost_mask = self._boost_locations[:, 2] > 72
        kv[:, :, sel_boosts, IS_BOOST] = 1
        kv[:, :, sel_boosts, POS] = self._boost_locations  # [big_boost_mask]
        kv[:, :, sel_boosts, BOOST] = 1
        kv[:, :, sel_boosts, DEMO] = self.boost_timers  # [:, big_boost_mask]
        # q[:, :, ACTIONS.stop:] = boost_timers[:, ~big_boost_mask]

        # PLAYERS

        for idx, player in enumerate(state.players):
            kv[idx, :, idx, IS_SELF] = 1
            location = player.physics.location
            kv[:, :, idx, POS] = np.array([location.x, location.y, location.z])
            lin_vel = player.physics.velocity
            kv[:, :, idx, LIN_VEL] = np.array([lin_vel.x, lin_vel.y, lin_vel.z])
            rot = player.physics.rotation

            rot_mtx = euler_to_rotation(np.array([rot.pitch, rot.yaw, rot.roll]))
            kv[:, :, idx, FW] = rot_mtx[:, 0]
            kv[:, :, idx, UP] = rot_mtx[:, 2]

            ang_vel = player.physics.angular_velocity
            kv[:, :, idx, ANG_VEL] = np.array([ang_vel.x, ang_vel.y, ang_vel.z])
            kv[:, :, idx, BOOST] = player.boost / 100  # TODO: Check
            kv[:, :, idx, DEMO] = self.demo_timers[idx]
            kv[:, :, idx, ON_GROUND] = player.air_state == AirState.OnGround
            kv[:, :, idx, HAS_FLIP] = not player.has_double_jumped
            kv[:, :, idx, HAS_JUMP] = player.has_jumped

        teams = np.array([player.team for player in state.players])
        kv[:, :, :n_players, IS_MATE] = 1 - teams  # Default team is blue
        kv[:, :, :n_players, IS_OPP] = teams

        kv[teams == 1] *= self._invert
        kv[np.argwhere(teams == 1), ..., (IS_MATE, IS_OPP)] = kv[np.argwhere(teams == 1), ..., (IS_OPP, IS_MATE)]  # Swap teams

        kv /= self._norm

        for i in range(n_players):
            q[i, :, 0, : HAS_JUMP + 1] = kv[i, :, i, : HAS_JUMP + 1]

        self.add_relative_components(q, kv)
        # self.convert_to_relative(q, kv)
        # kv[:, :, :, 5:11] -= q[:, :, :, 5:11]

        # MASK
        m[:, :, n_players:lim_players] = 1

        current_obs = [(q[i], kv[i], m[i]) for i in range(n_players)]

        q, kv, m = current_obs[index]
        q[:, 0, ACTIONS] = previous_action

        return current_obs[index]
