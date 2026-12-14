"""Record scripted-expert demonstrations as a local LeRobot (v0.7.0) dataset.

Only successful episodes are written. Each frame stores the observation *before* the action and
the action sent at that step, plus the language task.

    python record_dataset.py --episodes 200                       # -> data/tx60_pick_place
    python record_dataset.py --episodes 2 --root /tmp/tx60_test   # quick test

Keys: observation.images.front, observation.images.wrist (video, 256x256x3),
      observation.state (7), action (7), task (string). fps = 20.
Nothing is uploaded to the Hub.
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from expert import ScriptedExpert
from tx60_env import ACTION_NAMES, STATE_NAMES, TASK, TX60PickPlaceEnv

HERE = Path(__file__).resolve().parent
REPO_ID = "local/tx60_pick_place"
DEFAULT_ROOT = HERE / "data" / "tx60_pick_place"


def features(image_size: int = 256) -> dict:
    img = {"dtype": "video", "shape": (image_size, image_size, 3),
           "names": ["height", "width", "channels"], "info": {"is_depth_map": False}}
    return {
        "observation.images.front": dict(img),
        "observation.images.wrist": dict(img),
        "observation.state": {"dtype": "float32", "shape": (7,), "names": STATE_NAMES},
        "action": {"dtype": "float32", "shape": (7,), "names": ACTION_NAMES},
    }


def rollout(env, expert, seed):
    """Run one expert episode; return (success, list of frame dicts)."""
    obs, _ = env.reset(seed=seed)
    expert.reset()
    frames = []
    for _ in range(env.max_steps):
        action = expert.act(obs)
        frames.append({**obs, "action": action, "task": TASK})
        obs, _, term, trunc, info = env.step(action)
        if term or trunc:
            break
    return env.is_success(), frames


def save_video(frames, path, fps):
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=1) as w:
        for f in frames:
            w.append_data(np.concatenate([f["observation.images.front"], f["observation.images.wrist"]], 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_videos", type=int, default=3)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = Path(args.root)
    if root.exists():
        if not args.overwrite:
            raise SystemExit(f"{root} exists; pass --overwrite to replace it")
        shutil.rmtree(root)

    env = TX60PickPlaceEnv()
    ds = LeRobotDataset.create(repo_id=REPO_ID, fps=env.fps, features=features(env.image_size),
                               root=root, robot_type="staubli_tx60", use_videos=True,
                               image_writer_threads=4)
    expert = ScriptedExpert(env, rng=np.random.default_rng(args.seed))
    saved, tried, t0 = 0, 0, time.time()
    seed = args.seed
    while saved < args.episodes:
        ok, frames = rollout(env, expert, seed)
        tried += 1
        seed += 1
        if not ok:
            print(f"  seed {seed - 1}: expert failed, skipped")
            continue
        for f in frames:
            ds.add_frame(f)
        ds.save_episode()
        if saved < args.n_videos:
            save_video(frames, HERE / "outputs" / "sample_episodes" / f"episode_{saved:03d}.mp4", env.fps)
        saved += 1
        if saved % 20 == 0 or saved == args.episodes:
            print(f"saved {saved}/{args.episodes} episodes ({tried} tried, {time.time() - t0:.0f} s)")
    ds.finalize()
    print(f"dataset at {root}: {ds.meta.total_episodes} episodes, {ds.meta.total_frames} frames, "
          f"{tried} expert rollouts ({100 * saved / tried:.1f}% success)")


if __name__ == "__main__":
    main()
