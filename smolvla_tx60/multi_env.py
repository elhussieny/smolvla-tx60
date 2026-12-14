"""Language-conditioned variant of the TX60 pick-and-place task: three objects, pick the named one.

Objects (all 40 mm wide and 40 mm tall, 0.15 kg), resting on an enlarged 240 x 240 mm fixture plate:
    red cube, green cylinder, yellow hexagonal prism (40 mm across flats)
Each reset places all three at random, non-overlapping poses (centres within +-85 mm of the fixture
centre, >= 85 mm apart so the open fingers clear the neighbours, yaw uniform in [-180, 180] deg) and
picks one target. The instruction names it, e.g. "pick the green cylinder and place it in the bin".

Success: the target lies in the bin (same test as TX60PickPlaceEnv: inside the walls, below the rim, at
rest, gripper open and not touching it) and no other object is in the bin.

Observation and action spaces are identical to TX60PickPlaceEnv (two 256x256 cameras, 7-D state,
7-D absolute joint/gripper targets, clipped and rate-limited to the TX60 limits, 20 Hz, 20 s cap).
The original scene XML is not modified; the extra objects are added to the MjSpec before compiling.
"""
from __future__ import annotations

import mujoco
import numpy as np

import tx60_env as E
from scene import GRIP_OPEN_MAX
from tx60_env import TX60PickPlaceEnv

OBJECTS = [
    # key, name used in the instruction, colour, grasp symmetry period (None = any yaw)
    dict(key="cube", name="red cube", rgba=(0.85, 0.15, 0.12, 1), period=np.pi / 2),
    dict(key="cylinder", name="green cylinder", rgba=(0.15, 0.65, 0.2, 1), period=None),
    dict(key="hex", name="yellow hexagonal prism", rgba=(0.95, 0.78, 0.1, 1), period=np.pi / 3),
]
FIXTURE_HALF = 0.12          # enlarged plate half-width [m]
SPREAD = 0.085               # object centres within +-SPREAD of the fixture centre
MIN_SEP = 0.085              # min centre distance: open fingers reach ~52 mm, neighbour edge >= 62 mm
OBJ_Z0 = E.TABLE_Z + 0.01 + 0.02


def task_for(i: int) -> str:
    return f"pick the {OBJECTS[i]['name']} and place it in the bin"


TASKS = [task_for(i) for i in range(len(OBJECTS))]


class TX60MultiEnv(TX60PickPlaceEnv):
    def __init__(self, **kw):
        super().__init__(spec_hook=self._spec_hook, **kw)
        m = self.model
        bodies = ["part", "obj_cylinder", "obj_hex"]
        joints = ["part_joint", "obj_cylinder_joint", "obj_hex_joint"]
        geoms = ["part_geom", "obj_cylinder_geom", "obj_hex_geom"]
        self.obj_qadr = [m.joint(j).qposadr[0] for j in joints]
        self.obj_dofadr = [m.joint(j).dofadr[0] for j in joints]
        self.obj_geom = [m.geom(g).id for g in geoms]
        self.obj_body = [m.body(b).id for b in bodies]
        self.target = 0
        self.task = TASKS[0]
        self.grasp_period = OBJECTS[0]["period"]

    @staticmethod
    def _spec_hook(spec: mujoco.MjSpec):
        spec.geom("fixture_plate").size = [FIXTURE_HALF, FIXTURE_HALF, 0.005]
        part = spec.geom("part_geom")
        fr = list(part.friction)
        # green cylinder
        b = spec.worldbody.add_body(name="obj_cylinder", pos=[0.45, -0.05, 0.3])
        b.add_freejoint(name="obj_cylinder_joint")
        b.add_geom(name="obj_cylinder_geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.02, 0.02, 0],
                   mass=0.15, rgba=OBJECTS[1]["rgba"], friction=fr, condim=4)
        # yellow hexagonal prism, flats facing +-x at yaw 0 (same grasp convention as the cube)
        r = 0.02 / np.cos(np.pi / 6)
        verts = []
        for z in (-0.02, 0.02):
            for k in range(6):
                a = np.pi / 6 + k * np.pi / 3
                verts += [r * np.cos(a), r * np.sin(a), z]
        spec.add_mesh(name="hex_mesh", uservert=verts)
        b = spec.worldbody.add_body(name="obj_hex", pos=[0.45, -0.25, 0.3])
        b.add_freejoint(name="obj_hex_joint")
        b.add_geom(name="obj_hex_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="hex_mesh",
                   mass=0.15, rgba=OBJECTS[2]["rgba"], friction=fr, condim=4)

    # ------------------------------------------------------------------ helpers
    def _select(self, i: int):
        """Point the base-class 'part' attributes at object i, so its success test and the expert
        operate on the target."""
        self.target = i
        self.part_qadr = self.obj_qadr[i]
        self.part_dofadr = self.obj_dofadr[i]
        self.part_geom = self.obj_geom[i]
        self.part_body = self.obj_body[i]
        self.grasp_period = OBJECTS[i]["period"]
        self.task = TASKS[i]

    def _in_bin(self, i: int) -> bool:
        p = self.data.qpos[self.obj_qadr[i]:self.obj_qadr[i] + 3]
        return bool(np.all(np.abs(p[:2] - E.BIN_XY) < E.BIN_INNER_HALF) and E.TABLE_Z < p[2] < E.BIN_RIM_Z)

    def object_xy(self):
        return [self.data.qpos[a:a + 2].copy() for a in self.obj_qadr]

    def _sample_layout(self):
        for _ in range(1000):
            xy = E.FIXTURE_XY + self.rng.uniform(-SPREAD, SPREAD, (3, 2))
            d = [np.linalg.norm(xy[i] - xy[j]) for i in range(3) for j in range(i + 1, 3)]
            if min(d) >= MIN_SEP:
                return xy
        raise RuntimeError("could not place the objects")

    # ------------------------------------------------------------------ gym API
    def reset(self, seed: int | None = None, target: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[self.qadr] = self.home_q
        xy = self._sample_layout()
        yaws = self.rng.uniform(-np.pi, np.pi, 3)
        tgt = int(self.rng.integers(len(OBJECTS))) if target is None else int(target)
        for i, a in enumerate(self.obj_qadr):
            d.qpos[a:a + 3] = [xy[i, 0], xy[i, 1], OBJ_Z0 + 0.001]
            d.qpos[a + 3:a + 7] = [np.cos(yaws[i] / 2), 0, 0, np.sin(yaws[i] / 2)]
        self._select(tgt)
        self.cmd = np.concatenate([self.home_q, [GRIP_OPEN_MAX]])
        self._apply_ctrl(self.cmd)
        mujoco.mj_forward(m, d)
        for _ in range(100):
            mujoco.mj_step(m, d)
        self.steps = 0
        self.part_yaw0 = float(yaws[tgt])
        return self.get_obs(), {"task": self.task, "target": tgt, "object_xy": xy, "object_yaw": yaws}

    def is_success(self) -> bool:
        others_clear = not any(self._in_bin(i) for i in range(len(OBJECTS)) if i != self.target)
        return bool(super().is_success() and others_clear)

    def wrong_object_in_bin(self) -> bool:
        return any(self._in_bin(i) for i in range(len(OBJECTS)) if i != self.target)

    def step(self, action):
        obs, rew, term, trunc, info = super().step(action)
        info["task"] = self.task
        info["target"] = self.target
        return obs, rew, term, trunc, info
