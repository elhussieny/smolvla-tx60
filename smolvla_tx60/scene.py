"""Build the TX60 pick-and-place MuJoCo model.

assets/scene_pick_place.xml includes the original, unmodified ../mujoco/staubli_tx60/tx60.xml.
This module attaches assets/gripper.xml to link_6 at the flange (with MjSpec) and returns the
compiled model.  `python scene.py` also writes build/tx60_pick_place.xml (a flattened copy you
can open with `python -m mujoco.viewer --mjcf=build/tx60_pick_place.xml`).
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
SCENE_XML = HERE / "assets" / "scene_pick_place.xml"
GRIPPER_XML = HERE / "assets" / "gripper.xml"

ARM_JOINTS = [f"joint_{i}" for i in range(1, 7)]
# TX60 data sheet (identical to the joint ranges in tx60.xml and the URDF velocity limits)
JOINT_LOW_DEG = np.array([-180.0, -127.5, -142.5, -270.0, -122.5, -270.0])
JOINT_HIGH_DEG = np.array([180.0, 127.5, 142.5, 270.0, 132.5, 270.0])
MAX_SPEED_DEG = np.array([435.0, 410.0, 540.0, 995.0, 1065.0, 1445.0])

# Gripper: opening = gap between the finger pads [m]; actuator ctrl = finger travel q = (0.08 - opening)/2
GRIP_OPEN_MAX = 0.08
GRIP_SPEED = 0.15  # [m/s] opening rate limit

# Arm servo gains used in this scene. The original tx60.xml gains (1500/1500/800/150/150/50) track
# well without payload; the gripper adds ~0.45 kg at the wrist, so the wrist servos are stiffened
# here (in the compiled model only - the source XML is untouched). Tuned with test_scene_tracking.
ARM_KP = [1500, 1500, 800, 300, 300, 150]
ARM_KV = [60, 60, 30, 10, 10, 4]


def build_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(SCENE_XML))
    grip = mujoco.MjSpec.from_file(str(GRIPPER_XML))
    link6 = spec.body("link_6")
    # flange frame = link_6 frame (tool0); joint_6 axis (+z) is the approach direction
    frame = link6.add_frame(pos=[0, 0, 0])
    frame.attach_body(grip.body("gripper_base"), "", "")
    for i, (kp, kv) in enumerate(zip(ARM_KP, ARM_KV)):
        act = spec.actuator(ARM_JOINTS[i])
        act.gainprm[0] = kp
        act.biasprm[1] = -kp
        act.biasprm[2] = -kv
    # stand the arm in a pose above the table ("ready")
    return spec


def build_model(spec_hook=None) -> mujoco.MjModel:
    """Compile the scene; `spec_hook(spec)` may edit the MjSpec first (used by robustness_eval.py)."""
    spec = build_spec()
    if spec_hook is not None:
        spec_hook(spec)
    return spec.compile()


if __name__ == "__main__":
    spec = build_spec()
    model = spec.compile()
    out = HERE / "build" / "tx60_pick_place.xml"
    out.parent.mkdir(exist_ok=True)
    xml = spec.to_xml()
    # make mesh paths absolute so the flattened file can be opened from anywhere
    xml = xml.replace('meshdir="../../mujoco/staubli_tx60/assets"',
                      f'meshdir="{(HERE.parent / "mujoco" / "staubli_tx60" / "assets").as_posix()}"')
    out.write_text(xml)
    print(f"wrote {out}")
    print(f"nq={model.nq} nv={model.nv} nu={model.nu} ncam={model.ncam} timestep={model.opt.timestep}")
    print("actuators:", [model.actuator(i).name for i in range(model.nu)])
    print("cameras:", [model.camera(i).name for i in range(model.ncam)])
