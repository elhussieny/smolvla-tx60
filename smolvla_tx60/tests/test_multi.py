"""Unit tests for the three-object, language-conditioned environment and dataset."""
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tx60_env as E  # noqa: E402
from multi_env import MIN_SEP, OBJECTS, TASKS, TX60MultiEnv  # noqa: E402
from scene import GRIP_OPEN_MAX  # noqa: E402


@pytest.fixture(scope="module")
def env():
    return TX60MultiEnv(render=False)


def test_reset_layout_and_task(env):
    seen = set()
    for s in range(30):
        obs, info = env.reset(seed=s)
        assert obs["observation.state"].shape == (7,)
        assert info["task"] == TASKS[info["target"]]
        assert OBJECTS[info["target"]]["name"] in info["task"]
        xy = env.object_xy()
        d = [np.linalg.norm(xy[i] - xy[j]) for i in range(3) for j in range(i + 1, 3)]
        assert min(d) >= MIN_SEP - 2e-3                      # no overlaps after settling
        for a in env.obj_qadr:                                 # all resting on the plate
            assert abs(env.data.qpos[a + 2] - (E.TABLE_Z + 0.03)) < 2e-3
        assert not env.is_success()
        seen.add(info["target"])
    assert seen == {0, 1, 2}
    env.reset(seed=5, target=2)
    assert env.target == 2 and env.task == TASKS[2]


def _drop(env, i, settle=300):
    a = env.obj_qadr[i]
    env.data.qpos[a:a + 3] = [E.BIN_XY[0], E.BIN_XY[1], E.TABLE_Z + 0.05]
    env.data.qpos[a + 3:a + 7] = [1, 0, 0, 0]
    env.data.qvel[env.obj_dofadr[i]:env.obj_dofadr[i] + 6] = 0
    env.cmd[6] = GRIP_OPEN_MAX
    env._apply_ctrl(env.cmd)
    for _ in range(settle):
        mujoco.mj_step(env.model, env.data)


def test_success_requires_the_named_object(env):
    for tgt in range(3):
        env.reset(seed=1, target=tgt)
        _drop(env, tgt)
        assert env.is_success(), OBJECTS[tgt]["name"]
        assert not env.wrong_object_in_bin()
        env.reset(seed=1, target=tgt)
        _drop(env, (tgt + 1) % 3)                              # wrong object in the bin
        assert not env.is_success()
        assert env.wrong_object_in_bin()


def test_recorded_multi_dataset():
    pytest.importorskip("lerobot")
    root = ROOT / "data" / "tx60_multi"
    if not (root / "meta" / "info.json").exists():
        pytest.skip("multi-object dataset not recorded yet")
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    meta = LeRobotDatasetMetadata("local/tx60_multi", root=root)
    assert meta.fps == 20
    assert set(meta.tasks.index) == set(TASKS)
    assert meta.total_episodes >= 300
