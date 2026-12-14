"""Record the three-object, language-conditioned dataset (LeRobot format, saved locally only).

    python record_multi.py --check 60                 # expert success per target, no rendering
    python record_multi.py --episodes 300             # balanced: episode i targets object i % 3
    python record_multi.py --episodes 900 --root data/tx60_multi900 --seed 100000   # larger set

Same features as record_dataset.py (two 256x256 videos, 7-D state, 7-D action); the task string
differs per episode ("pick the <colour> <shape> and place it in the bin").
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np

from expert import ScriptedExpert
from multi_env import OBJECTS, TX60MultiEnv
from record_dataset import features, save_video

HERE = Path(__file__).resolve().parent
REPO_ID = "local/tx60_multi"
DEFAULT_ROOT = HERE / "data" / "tx60_multi"


def rollout(env, expert, seed, target, keep=True):
    obs, info = env.reset(seed=seed, target=target)
    expert.reset()
    frames = []
    for _ in range(env.max_steps):
        action = expert.act(obs)
        if keep:
            frames.append({**obs, "action": action, "task": info["task"]})
        obs, _, term, trunc, _ = env.step(action)
        if term or trunc:
            break
    return env.is_success(), frames


def check(n, seed):
    env = TX60MultiEnv(render=False)
    ex = ScriptedExpert(env, rng=np.random.default_rng(seed))
    ok = np.zeros(3, int)
    tot = np.zeros(3, int)
    wrong, t0, lens = 0, time.time(), []
    for e in range(n):
        tgt = e % 3
        s, _ = rollout(env, ex, seed + e, tgt, keep=False)
        ok[tgt] += s
        tot[tgt] += 1
        wrong += env.wrong_object_in_bin()
        lens.append(env.steps / env.fps)
        if not s:
            print(f"  failed: seed {seed + e}, target {OBJECTS[tgt]['name']}")
    for i in range(3):
        print(f"{OBJECTS[i]['name']:24s} {ok[i]}/{tot[i]}")
    print(f"total {ok.sum()}/{n} = {100 * ok.sum() / n:.1f}%, wrong object in bin {wrong}, "
          f"mean episode {np.mean(lens):.2f} s ({time.time() - t0:.0f} s wall)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_videos", type=int, default=3)
    ap.add_argument("--check", type=int, default=0, help="only run the expert N times and report")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.check:
        check(args.check, 20_000)
        return

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    root = Path(args.root)
    if root.exists():
        if not args.overwrite:
            raise SystemExit(f"{root} exists; pass --overwrite to replace it")
        shutil.rmtree(root)
    env = TX60MultiEnv()
    ds = LeRobotDataset.create(repo_id=f"local/{root.name}", fps=env.fps, features=features(env.image_size), root=root,
                               robot_type="staubli_tx60", use_videos=True, image_writer_threads=4)
    expert = ScriptedExpert(env, rng=np.random.default_rng(args.seed))
    saved, tried, seed, t0 = 0, 0, args.seed, time.time()
    per = np.zeros(3, int)
    while saved < args.episodes:
        tgt = saved % 3
        ok, frames = rollout(env, expert, seed, tgt)
        tried += 1
        seed += 1
        if not ok:
            print(f"  seed {seed - 1} ({OBJECTS[tgt]['name']}): expert failed, skipped")
            continue
        for f in frames:
            ds.add_frame(f)
        ds.save_episode()
        if saved < args.n_videos:
            save_video(frames, HERE / "outputs" / "multi" / f"episode_{saved:03d}.mp4", env.fps)
        per[tgt] += 1
        saved += 1
        if saved % 30 == 0 or saved == args.episodes:
            print(f"saved {saved}/{args.episodes} ({tried} tried, {time.time() - t0:.0f} s)", flush=True)
    ds.finalize()
    print(f"dataset at {root}: {ds.meta.total_episodes} episodes, {ds.meta.total_frames} frames, "
          f"per target {per.tolist()}, expert success {100 * saved / tried:.1f}%")


if __name__ == "__main__":
    main()
