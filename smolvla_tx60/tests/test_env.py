"""Unit tests: env shapes, joint-limit clipping, speed limiting, success detection, dataset schema.

    pytest -q tests
"""
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scene import JOINT_HIGH_DEG, JOINT_LOW_DEG, MAX_SPEED_DEG  # noqa: E402
from tx60_env import (BIN_XY, GRIP_OPEN_MAX, TABLE_Z, TASK, TX60PickPlaceEnv)  # noqa: E402

IMG_KEYS = ("observation.images.front", "observation.images.wrist")


@pytest.fixture(scope="module")
def env():
    e = TX60PickPlaceEnv(render=True)
    yield e
    e.close()


@pytest.fixture(scope="module")
def env_norender():
    return TX60PickPlaceEnv(render=False)


# ---------------------------------------------------------------- shapes
def test_reset_and_step_shapes(env):
    obs, info = env.reset(seed=0)
    assert set(obs) == {*IMG_KEYS, "observation.state"}
    for k in IMG_KEYS:
        assert obs[k].shape == (256, 256, 3) and obs[k].dtype == np.uint8
        assert obs[k].std() > 1.0, f"{k} looks blank"
    assert obs["observation.state"].shape == (7,) and obs["observation.state"].dtype == np.float32
    assert info["task"] == TASK
    a = obs["observation.state"].copy()
    out = env.step(a)
    assert len(out) == 5
    obs2, rew, term, trunc, info2 = out
    assert obs2["observation.state"].shape == (7,)
    assert isinstance(term, bool) and isinstance(trunc, bool) and "is_success" in info2


def test_reset_randomization(env_norender):
    e = env_norender
    poses = []
    for s in range(20):
        e.reset(seed=s)
        p, _ = e.part_pose()
        poses.append(p[:2])
        assert abs(e.part_yaw0) <= np.radians(30) + 1e-9
    poses = np.array(poses)
    assert np.all(np.abs(poses - [0.45, -0.15]) <= 0.05 + 2e-3)
    assert poses.std(0).min() > 0.01  # actually randomized
    e.reset(seed=3); p1, _ = e.part_pose()
    e.reset(seed=3); p2, _ = e.part_pose()
    np.testing.assert_allclose(p1, p2)  # seeded


# ---------------------------------------------------------------- clipping
def test_joint_limit_clipping(env_norender):
    e = env_norender
    e.reset(seed=0)
    big = np.array([10, 10, 10, 10, 10, 10, 1.0])
    np.testing.assert_allclose(e.clip_action(big)[:6], np.radians(JOINT_HIGH_DEG))
    np.testing.assert_allclose(e.clip_action(-big)[:6], np.radians(JOINT_LOW_DEG))
    assert e.clip_action(big)[6] == pytest.approx(GRIP_OPEN_MAX)
    assert e.clip_action(-big)[6] == pytest.approx(0.0)
    # the TX60 data-sheet limits (A5 is asymmetric)
    np.testing.assert_allclose(JOINT_LOW_DEG, [-180, -127.5, -142.5, -270, -122.5, -270])
    np.testing.assert_allclose(JOINT_HIGH_DEG, [180, 127.5, 142.5, 270, 132.5, 270])
    # model joint ranges agree with the limits used for clipping
    m = e.model
    rng = np.degrees([m.joint(f"joint_{i}").range for i in range(1, 7)])
    np.testing.assert_allclose(rng[:, 0], JOINT_LOW_DEG, atol=1e-4)
    np.testing.assert_allclose(rng[:, 1], JOINT_HIGH_DEG, atol=1e-4)
    for _ in range(40):  # commanded targets never leave the limits
        e.step(big)
        assert np.all(e.cmd[:6] <= np.radians(JOINT_HIGH_DEG) + 1e-9)


# ---------------------------------------------------------------- speed limiting
def test_speed_limiting(env_norender):
    e = env_norender
    e.reset(seed=0)
    vmax = np.radians(MAX_SPEED_DEG)
    target = np.concatenate([np.radians(JOINT_LOW_DEG), [0.0]])
    prev = e.cmd.copy()
    for _ in range(5):
        e.step(target)
        d = np.abs(e.cmd - prev)
        assert np.all(d[:6] <= vmax * e.dt + 1e-9)
        assert d[6] <= 0.15 * e.dt + 1e-9
        prev = e.cmd.copy()
    # at least one joint actually moved at its speed limit
    assert np.any(np.isclose(d[:6], vmax * e.dt))
    # small requests pass through unchanged
    e.reset(seed=0)
    small = e.cmd + np.array([0.001] * 6 + [0.0])
    e.step(small)
    np.testing.assert_allclose(e.cmd, small, atol=1e-9)


# ---------------------------------------------------------------- success detection
def _place_part(e, xyz, open_gripper=True, settle=200):
    d = e.data
    a = e.part_qadr
    d.qpos[a:a + 3] = xyz
    d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
    d.qvel[e.part_dofadr:e.part_dofadr + 6] = 0
    e.cmd[6] = GRIP_OPEN_MAX if open_gripper else 0.0
    e._apply_ctrl(e.cmd)
    for _ in range(settle):
        mujoco.mj_step(e.model, d)


def test_success_detection(env_norender):
    e = env_norender
    e.reset(seed=0)
    assert not e.is_success()                       # part on the fixture
    _place_part(e, [BIN_XY[0], BIN_XY[1], TABLE_Z + 0.04])
    assert e.is_success()                           # in the bin, released, at rest
    d = e.data
    d.qvel[e.part_dofadr:e.part_dofadr + 3] = [0, 0, -0.5]
    assert not e.is_success()                       # still moving
    e.reset(seed=0)
    _place_part(e, [BIN_XY[0] + 0.12, BIN_XY[1], TABLE_Z + 0.03])
    assert not e.is_success()                       # next to the bin
    e.reset(seed=0)
    _place_part(e, [BIN_XY[0], BIN_XY[1], TABLE_Z + 0.04], open_gripper=False)
    assert not e.is_success()                       # gripper not released (opening < 50 mm)


def test_episode_cap(env_norender):
    e = env_norender
    e.reset(seed=0)
    assert e.max_steps == 20 * e.fps
    hold = np.concatenate([e.home_q, [GRIP_OPEN_MAX]])
    trunc = False
    for _ in range(e.max_steps):
        _, _, term, trunc, _ = e.step(hold)
        if term or trunc:
            break
    assert trunc and e.steps == e.max_steps


# ---------------------------------------------------------------- dataset schema
def _check_schema(meta):
    f = meta.features
    assert meta.fps == 20
    assert f["observation.state"]["shape"] in [(7,), [7]]
    assert f["action"]["shape"] in [(7,), [7]]
    for k in IMG_KEYS:
        assert f[k]["dtype"] == "video"
        assert tuple(f[k]["shape"]) == (256, 256, 3)
    assert TASK in list(meta.tasks.index)


def test_dataset_schema_tmp(tmp_path):
    pytest.importorskip("lerobot")
    import record_dataset as rd
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from expert import ScriptedExpert

    e = TX60PickPlaceEnv(render=True)
    ds = LeRobotDataset.create(repo_id="local/test", fps=e.fps, features=rd.features(), root=tmp_path / "ds",
                               robot_type="staubli_tx60", use_videos=True)
    ok, frames = rd.rollout(e, ScriptedExpert(e, rng=np.random.default_rng(0)), seed=0)
    assert ok
    for fr in frames[:30]:
        ds.add_frame(fr)
    ds.save_episode()
    ds.finalize()
    ds2 = LeRobotDataset("local/test", root=tmp_path / "ds")
    _check_schema(ds2.meta)
    item = ds2[0]
    assert tuple(item["observation.state"].shape) == (7,)
    assert tuple(item["action"].shape) == (7,)
    assert tuple(item["observation.images.front"].shape) == (3, 256, 256)
    assert item["task"] == TASK


def test_recorded_dataset_schema():
    pytest.importorskip("lerobot")
    root = ROOT / "data" / "tx60_pick_place"
    if not (root / "meta" / "info.json").exists():
        pytest.skip("dataset not recorded yet")
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    meta = LeRobotDatasetMetadata("local/tx60_pick_place", root=root)
    _check_schema(meta)
    assert meta.total_episodes >= 200
