"""Gym-style TX60 pick-and-place environment (MuJoCo).

Task: "pick the part and place it in the bin".

Observation (dict, LeRobot key names):
    observation.images.front  uint8 (256, 256, 3)   fixed front camera
    observation.images.wrist  uint8 (256, 256, 3)   wrist camera
    observation.state         float32 (7,)          6 joint angles [rad] + gripper opening [m]
Action: float32 (7,) absolute targets: 6 joint positions [rad] + gripper opening [m] (0 = closed,
    0.08 = open). Targets are clipped to the TX60 joint limits and rate-limited to the TX60 maximum
    joint speeds (gripper: 0.15 m/s) before they reach the position servos.
Control at 20 Hz (25 physics substeps of 2 ms). Episode cap 20 s (400 steps).
Success: part inside the bin (within the walls, below the rim) and at rest, gripper open
    (released) and the fingers not touching the part. The episode terminates on success.
"""
from __future__ import annotations

import mujoco
import numpy as np

from ik import FlangeIK, tool_down_rotation
from scene import (ARM_JOINTS, GRIP_OPEN_MAX, GRIP_SPEED, JOINT_HIGH_DEG, JOINT_LOW_DEG,
                   MAX_SPEED_DEG, build_model)

TASK = "pick the part and place it in the bin"
STATE_NAMES = [f"joint_{i}" for i in range(1, 7)] + ["gripper_opening"]
ACTION_NAMES = STATE_NAMES

FIXTURE_XY = np.array([0.45, -0.15])
BIN_XY = np.array([0.45, 0.15])
BIN_INNER_HALF = 0.07          # inner half-width of the bin [m]
TABLE_Z = 0.20
BIN_RIM_Z = TABLE_Z + 0.085
PART_HALF = 0.02
PART_Z0 = TABLE_Z + 0.01 + PART_HALF   # resting on the 10 mm fixture plate
TCP_OFFSET = 0.095                     # flange -> TCP along the approach axis [m]
HOME_TCP = np.array([0.45, 0.0, 0.45])  # start pose: TCP above the table centre, tool pointing down


class TX60PickPlaceEnv:
    metadata = {"render_fps": 20}

    def __init__(self, image_size: int = 256, fps: int = 20, max_seconds: float = 20.0,
                 pos_range: float = 0.05, yaw_range_deg: float = 30.0, render: bool = True,
                 spec_hook=None):
        self.model = build_model(spec_hook)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.fps = fps
        self.dt = 1.0 / fps
        self.substeps = int(round(self.dt / m.opt.timestep))
        self.max_steps = int(round(max_seconds * fps))
        self.pos_range = pos_range
        self.yaw_range = np.radians(yaw_range_deg)
        self.image_size = image_size

        self.qadr = np.array([m.joint(j).qposadr[0] for j in ARM_JOINTS])
        self.vadr = np.array([m.joint(j).dofadr[0] for j in ARM_JOINTS])
        self.act_arm = np.array([m.actuator(j).id for j in ARM_JOINTS])
        self.act_grip = m.actuator("gripper").id
        self.fl_qadr = m.joint("finger_left").qposadr[0]
        self.fr_qadr = m.joint("finger_right").qposadr[0]
        self.part_qadr = m.joint("part_joint").qposadr[0]
        self.part_body = m.body("part").id
        self.part_dofadr = m.joint("part_joint").dofadr[0]
        self.finger_geoms = {m.geom("finger_left_geom").id, m.geom("finger_right_geom").id}
        self.part_geom = m.geom("part_geom").id
        self.tcp_site = m.site("tcp").id

        self.low = np.concatenate([np.radians(JOINT_LOW_DEG), [0.0]])          # float64 on purpose
        self.high = np.concatenate([np.radians(JOINT_HIGH_DEG), [GRIP_OPEN_MAX]])
        self.max_delta = np.concatenate([np.radians(MAX_SPEED_DEG), [GRIP_SPEED]]) * self.dt

        self.ik = FlangeIK(m)
        R = tool_down_rotation(np.pi)  # yaw pi gives joint_6 near 0 at home
        q_guess = np.radians([0, 30, 90, 0, 60, 0])
        self.home_q, err = self.ik.solve(HOME_TCP - R[:, 2] * TCP_OFFSET, R, q_guess)
        assert err < 1e-4, f"home IK failed ({err})"

        self._renderer = mujoco.Renderer(m, image_size, image_size) if render else None
        self.rng = np.random.default_rng()
        self.cmd = None
        self.steps = 0

    # ------------------------------------------------------------------ helpers
    def gripper_opening(self) -> float:
        q = self.data.qpos[self.fl_qadr]
        return float(GRIP_OPEN_MAX - 2.0 * q)

    def joint_angles(self) -> np.ndarray:
        return self.data.qpos[self.qadr].copy()

    def part_pose(self):
        a = self.part_qadr
        return self.data.qpos[a:a + 3].copy(), self.data.qpos[a + 3:a + 7].copy()

    def tcp_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.tcp_site].copy()

    def _apply_ctrl(self, cmd: np.ndarray):
        self.data.ctrl[self.act_arm] = cmd[:6]
        self.data.ctrl[self.act_grip] = 0.5 * (GRIP_OPEN_MAX - cmd[6])

    def _render(self, cam: str) -> np.ndarray:
        if self._renderer is None:
            return np.zeros((self.image_size, self.image_size, 3), np.uint8)
        self._renderer.update_scene(self.data, camera=cam)
        return self._renderer.render().copy()

    def get_obs(self) -> dict:
        state = np.concatenate([self.joint_angles(), [self.gripper_opening()]]).astype(np.float32)
        return {"observation.images.front": self._render("front"),
                "observation.images.wrist": self._render("wrist"),
                "observation.state": state}

    def fingers_touch_part(self) -> bool:
        d = self.data
        for i in range(d.ncon):
            c = d.contact[i]
            pair = {c.geom1, c.geom2}
            if self.part_geom in pair and pair & self.finger_geoms:
                return True
        return False

    def is_success(self) -> bool:
        p, _ = self.part_pose()
        inside = (np.all(np.abs(p[:2] - BIN_XY) < BIN_INNER_HALF - PART_HALF + 0.005)
                  and TABLE_Z < p[2] < BIN_RIM_Z)
        released = self.gripper_opening() > 0.05 and not self.fingers_touch_part()
        at_rest = np.linalg.norm(self.data.qvel[self.part_dofadr:self.part_dofadr + 3]) < 0.05
        return bool(inside and released and at_rest)

    # ------------------------------------------------------------------ gym API
    def clip_action(self, action) -> np.ndarray:
        return np.clip(np.asarray(action, float), self.low, self.high)

    def rate_limit(self, target: np.ndarray) -> np.ndarray:
        return self.cmd + np.clip(target - self.cmd, -self.max_delta, self.max_delta)

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[self.qadr] = self.home_q
        xy = FIXTURE_XY + self.rng.uniform(-self.pos_range, self.pos_range, 2)
        yaw = self.rng.uniform(-self.yaw_range, self.yaw_range)
        a = self.part_qadr
        d.qpos[a:a + 3] = [xy[0], xy[1], PART_Z0 + 0.001]
        d.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.cmd = np.concatenate([self.home_q, [GRIP_OPEN_MAX]])
        self._apply_ctrl(self.cmd)
        mujoco.mj_forward(m, d)
        for _ in range(100):  # 0.2 s settle
            mujoco.mj_step(m, d)
        self.steps = 0
        self.part_yaw0 = yaw
        return self.get_obs(), {"task": TASK, "part_xy": xy, "part_yaw": yaw}

    def step(self, action):
        target = self.clip_action(action)
        self.cmd = self.rate_limit(target)
        self._apply_ctrl(self.cmd)
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        success = self.is_success()
        obs = self.get_obs()
        terminated = success
        truncated = self.steps >= self.max_steps
        return obs, float(success), terminated, truncated, {"is_success": success, "task": TASK}

    def render(self, camera: str = "front") -> np.ndarray:
        return self._render(camera)

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
