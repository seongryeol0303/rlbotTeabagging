from collections import deque
from typing import Any

import numpy as np
from rlgym.rocket_league import common_values, math


from rlbot.flat import GamePacket, AirState, PlayerInfo, BallInfo, Physics, Vector3, Rotator

import gym


class LucyObsBuilder:
    default_action = np.zeros(8)

    def __init__(self, index: int, action_stacking: int = 5):

        stack_size = action_stacking
        n_players = 6

        self._invert = np.array(
            [1] * 5  # flags
            + [-1, -1, 1] * 5  # position, lin vel, ang vel, forward, up
            + [1] * 4  # flags
            + [1] * (8 * stack_size)  # previous actions
            + [1] * 0  # adjacency vector
            + [1]
        )  # key padding mask
        self._norm = np.ones_like(self._invert, dtype=float)
        self._norm[5:11] = common_values.CAR_MAX_SPEED
        self._norm[11:14] = common_values.CAR_MAX_ANG_VEL

        self._obs_shape = (1 + n_players, self._invert.shape[0])  # used for updating current_obs
        self._action_offset = 1 + (1 + n_players) * 0  # adjacency matrix and action stacking

        self.obs_shape = (1 + 1 + n_players, self._invert.shape[0])  # actual observation shape

        self.stack_size = stack_size
        self.action_stack = [deque(maxlen=stack_size) for _ in range(64)]
        for i in range(64):
            self.blank_stack(i)
        self.index = index

    def get_obs_space(self) -> gym.spaces.Space:
        return gym.spaces.Box(low=-np.inf, high=np.inf, shape=self.obs_shape, dtype=np.float32)

    def blank_stack(self, index: int) -> None:
        for _ in range(self.stack_size):
            self.action_stack[index].appendleft(self.default_action)

    def _update_state_and_obs(self, packet: GamePacket):
        obs = np.zeros(self._obs_shape)
        obs[:, -1] = 1  # key padding mask

        # Ball
        ball = packet.balls[0]
        obs[0, 3] = 1  # ball flag
        location = ball.physics.location
        obs[0, 5:8] = np.array([location.x, location.y, location.z])
        velocity = ball.physics.velocity
        obs[0, 8:11] = np.array([velocity.x, velocity.y, velocity.z])
        angular_velocity = ball.physics.angular_velocity
        obs[0, 11:14] = np.array([angular_velocity.x, angular_velocity.y, angular_velocity.z])
        # no forward, upward, boost amount, touching ground, flip and demoed info for ball
        obs[0, -1] = 0  # mark non-padded

        # Players
        for i, p_car in enumerate(packet.players, start=1):
            if p_car.team == 0:
                obs[i, 1] = 1
            else:
                obs[i, 2] = 1
            loc = p_car.physics.location
            obs[i, 5:8] = np.array([loc.x, loc.y, loc.z])
            vel = p_car.physics.velocity
            obs[i, 8:11] = np.array([vel.x, vel.y, vel.z])
            ang_vel = p_car.physics.angular_velocity
            obs[i, 11:14] = np.array([ang_vel.x, ang_vel.y, ang_vel.z])

            rot = p_car.physics.rotation
            # _rotation_mtx = math.quat_to_rot_mtx(euler_to_quaternion_p_y_r(rot.pitch, rot.yaw, rot.roll))
            _rotation_mtx = math.euler_to_rotation(np.array([rot.pitch, rot.yaw, rot.roll]))
            forward = _rotation_mtx[:, 0]
            obs[i, 14:17] = forward
            up = _rotation_mtx[:, 2]
            obs[i, 17:20] = up
            # print(f"Rotation matrix for player {i}: {_rotation_mtx[:, 2]}")
            obs[i, 20] = p_car.boost / 100.0  # Normalize boost amount
            obs[i, 21] = p_car.air_state == AirState.OnGround
            # https://github.com/RLGym/rlgym-compat/blob/main/rlgym_compat/game_state.py#L60
            # has_flip = not p_car.has_double_jumped
            rlbot_has_flip = not p_car.has_double_jumped
            obs[i, 22] = rlbot_has_flip
            obs[i, 23] = p_car.demolished_timeout != -1
            obs[i, -1] = 0  # mark non-padded

        obs /= self._norm

        self.current_obs = obs
        self.current_state = packet

    def build_obs(self, packet: GamePacket, previous_action: np.ndarray) -> Any:

        self.action_stack[self.index].appendleft(previous_action)

        self._update_state_and_obs(packet)

        obs = self.current_obs.copy()

        player_idx = self.index + 1  # ball is first
        obs[player_idx, 0] = 1  # main player flag
        # if orange swap teams and invert x and y
        if packet.players[self.index].team == common_values.ORANGE_TEAM:
            obs[:, [1, 2]] = obs[:, [2, 1]]
            obs *= self._invert

        query = obs[[player_idx], :]
        # add previous actions to player query
        query[0, -(self._action_offset + 8 * self.stack_size) : -self._action_offset] = np.concatenate(
            self.action_stack[self.index] or [np.array([])]
        )

        obs[:, 5:11] -= query[0, 5:11]  # relative position and linear velocity
        obs = np.concatenate([query, obs])

        # Dictionary spaces are not supported with multi-instance envs,
        # so we need to put the outputs (query, obs and mask) into a single numpy array
        return obs


# Input [x,y,z,w] list with quat
def toEulerAngle(q, log=True):
    from math import atan2, asin, copysign, fabs, pi as M_PI

    # roll (x-axis rotation)
    sinr_cosp = +2.0 * (q.w * q.x + q.y * q.z)
    cosr_cosp = +1.0 - 2.0 * (q.x * q.x + q.y * q.y)
    roll = atan2(sinr_cosp, cosr_cosp)

    # pitch (y-axis rotation)
    sinp = +2.0 * (q.w * q.y - q.z * q.x)
    if fabs(sinp) >= 1:
        pitch = copysign(M_PI / 2, sinp)  # use 90 degrees if out of range
    else:
        pitch = asin(sinp)

    # yaw (z-axis rotation)
    siny_cosp = +2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = +1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    yaw = atan2(siny_cosp, cosy_cosp)

    if log:
        print("Transform quaternion(x,y,z,w) to Euler angles:")
        print("- Input:\n\t· Quat: " + str(q))
        print("Output:")
        print("\t· Roll: " + str(roll))
        print("\t· Pitch: " + str(pitch))
        print("\t· Yaw: " + str(yaw))
    return [roll, pitch, yaw]


if __name__ == "__main__":
    from math import pi as M_PI

    p1 = PlayerInfo(
        physics=Physics(
            location=Vector3(1000, 0, 100),
            rotation=Rotator(0, 0, 0),
            velocity=Vector3(0, 0, 0),
            angular_velocity=Vector3(0, 0, 0),
        ),
        team=0,
        demolished_timeout=-1,
        boost=50,
        air_state=AirState.OnGround,
    )
    p2 = PlayerInfo(
        physics=Physics(
            location=Vector3(400, 0, 100),
            rotation=Rotator(0, 0, 0),
            velocity=Vector3(0, 0, 0),
            angular_velocity=Vector3(0, 0, 0),
        ),
        team=0,
        demolished_timeout=-1,
        boost=50,
        air_state=AirState.OnGround,
    )
    p3 = PlayerInfo(
        physics=Physics(
            location=Vector3(0, 400, 100),
            rotation=Rotator(0, 0, 0),
            velocity=Vector3(0, 0, 0),
            angular_velocity=Vector3(0, 0, 0),
        ),
        team=0,
        demolished_timeout=-1,
        boost=50,
        air_state=AirState.OnGround,
    )
    p4 = PlayerInfo(
        physics=Physics(
            location=Vector3(400, 400, 100),
            rotation=Rotator(0.0, 3.141592653589793, 1.5707962671902482),
            velocity=Vector3(0, 20, 0),
            angular_velocity=Vector3(0, 0, 0),
        ),
        team=0,
        demolished_timeout=-1,
        boost=50,
        air_state=AirState.OnGround,
    )

    ball = BallInfo(
        physics=Physics(
            location=Vector3(0, 0, 100),
            rotation=Rotator(0, 0, 0),
            velocity=Vector3(0, 0, 0),
            angular_velocity=Vector3(0, 0, 0),
        ),
    )
    packet = GamePacket(
        players=[p1, p2, p3, p4],
        balls=[ball],
    )

    obs_builder = LucyObsBuilder(0, action_stacking=5)

    obs = obs_builder.build_obs(packet, LucyObsBuilder.default_action)

    print(obs)
