"""Evaluate a fine-tuned SmolVLA checkpoint on CPU in the TX60 pick-and-place env.

    python eval_cpu.py --checkpoint <run>/checkpoints/last/pretrained_model --episodes 50

* device = cpu, torch threads = physical cores
* action chunking: the policy predicts a chunk of `chunk_size` (50) actions; we execute the first
  `--n_action_steps` of them before querying the policy again (default 25 = 1.25 s at 20 Hz)
* reports success rate, mean episode time and policy latency per chunk, next to the scripted expert
  on the same seeds; saves videos of 3 successes and 3 failures.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from expert import ScriptedExpert
from tx60_env import TASK, TX60PickPlaceEnv

HERE = Path(__file__).resolve().parent


def physical_cores() -> int:
    try:
        import psutil
        n = psutil.cpu_count(logical=False)
        if n:
            return n
    except ImportError:
        pass
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)) // 2)
    try:  # macOS
        import subprocess
        return int(subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"]).strip())
    except Exception:  # noqa: BLE001
        return max(1, (os.cpu_count() or 2) // 2)


def load_policy(ckpt: str, n_action_steps: int):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    policy = SmolVLAPolicy.from_pretrained(ckpt)
    policy.config.device = "cpu"
    policy.config.n_action_steps = n_action_steps
    # SmolVLA loads its VLM in bfloat16 (hard-coded in LeRobot 0.7.0); bf16 matmuls are ~25x slower
    # than fp32 on CPU, so run inference in float32.
    policy.to("cpu").float().eval()
    pre, post = make_pre_post_processors(
        policy_cfg=policy.config, pretrained_path=ckpt,
        preprocessor_overrides={"device_processor": {"device": "cpu"}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}})
    return policy, pre, post


def to_batch(obs: dict) -> dict:
    b = {"observation.state": torch.from_numpy(obs["observation.state"]).float()[None]}
    for k in ("observation.images.front", "observation.images.wrist"):
        b[k] = torch.from_numpy(obs[k]).permute(2, 0, 1).float()[None] / 255.0
    b["task"] = [TASK]
    return b


def save_video(frames, path, fps=20):
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=1) as w:
        for f in frames:
            w.append_data(f)


def frame_of(obs):
    return np.concatenate([obs["observation.images.front"], obs["observation.images.wrist"]], 1)


def run_policy_episode(env, policy, pre, post, seed, keep_frames):
    from lerobot.utils.constants import ACTION
    obs, _ = env.reset(seed=seed)
    policy.reset(); pre.reset(); post.reset()
    frames = [frame_of(obs)] if keep_frames else None
    chunk_ms = []
    success, steps = False, 0
    for steps in range(1, env.max_steps + 1):
        new_chunk = len(policy._queues[ACTION]) == 0
        t0 = time.perf_counter()
        with torch.inference_mode():
            batch = pre(to_batch(obs))
            act = policy.select_action(batch)
            act = post(act)
        if new_chunk:
            chunk_ms.append(1e3 * (time.perf_counter() - t0))
        obs, _, term, trunc, info = env.step(act.squeeze(0).cpu().numpy())
        if frames is not None:
            frames.append(frame_of(obs))
        if term or trunc:
            success = info["is_success"]
            break
    return success, steps / env.fps, chunk_ms, frames


def run_expert(env, seeds):
    ex = ScriptedExpert(env, rng=np.random.default_rng(12345))
    res = []
    for s in seeds:
        obs, _ = env.reset(seed=s)
        ex.reset()
        ms = []
        for k in range(1, env.max_steps + 1):
            t0 = time.perf_counter()
            a = ex.act(obs)
            ms.append(1e3 * (time.perf_counter() - t0))
            obs, _, term, trunc, info = env.step(a)
            if term or trunc:
                break
        res.append((info["is_success"], k / env.fps, float(np.mean(ms))))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help=".../checkpoints/<step>/pretrained_model")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--n_action_steps", type=int, default=25, help="actions executed per chunk")
    ap.add_argument("--seed", type=int, default=None, help="base seed (default: random)")
    ap.add_argument("--out", default=str(HERE / "outputs" / "eval"))
    ap.add_argument("--n_videos", type=int, default=3)
    ap.add_argument("--threads", type=int, default=None,
                    help="torch threads (default: physical cores; on Apple M-series the performance-core "
                         "count can be ~10%% faster)")
    args = ap.parse_args()

    torch.set_num_threads(args.threads or physical_cores())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = args.seed if args.seed is not None else int(np.random.default_rng().integers(1e6, 2e6))
    seeds = [base + i for i in range(args.episodes)]

    env = TX60PickPlaceEnv()
    policy, pre, post = load_policy(args.checkpoint, args.n_action_steps)
    print(f"policy on cpu, {torch.get_num_threads()} threads, chunk {policy.config.chunk_size}, "
          f"executing {policy.config.n_action_steps} actions per chunk; seeds {seeds[0]}..{seeds[-1]}")

    results, n_succ_vid, n_fail_vid = [], 0, 0
    for i, s in enumerate(seeds):
        keep = n_succ_vid < args.n_videos or n_fail_vid < args.n_videos
        ok, t_ep, ms, frames = run_policy_episode(env, policy, pre, post, s, keep)
        results.append(dict(seed=s, success=bool(ok), time_s=t_ep, chunk_ms=ms))
        if frames is not None:
            if ok and n_succ_vid < args.n_videos:
                save_video(frames, out / "videos" / f"success_{n_succ_vid}_seed{s}.mp4"); n_succ_vid += 1
            elif not ok and n_fail_vid < args.n_videos:
                save_video(frames, out / "videos" / f"failure_{n_fail_vid}_seed{s}.mp4"); n_fail_vid += 1
        print(f"[{i + 1:2d}/{len(seeds)}] seed {s}: {'success' if ok else 'fail   '} {t_ep:5.2f} s, "
              f"chunk latency {np.mean(ms):7.1f} ms ({len(ms)} chunks)", flush=True)

    all_ms = np.concatenate([r["chunk_ms"] for r in results])
    succ = np.array([r["success"] for r in results])
    times = np.array([r["time_s"] for r in results])
    ex = run_expert(TX60PickPlaceEnv(render=False), seeds)
    summary = {
        "checkpoint": args.checkpoint, "episodes": len(seeds), "seeds": [seeds[0], seeds[-1]],
        "torch_threads": torch.get_num_threads(), "n_action_steps": args.n_action_steps,
        "policy": {
            "success_rate": float(succ.mean()),
            "mean_episode_time_s": float(times.mean()),
            "mean_episode_time_success_s": float(times[succ].mean()) if succ.any() else None,
            "chunk_latency_ms_mean": float(all_ms.mean()),
            "chunk_latency_ms_p50": float(np.percentile(all_ms, 50)),
            "chunk_latency_ms_p95": float(np.percentile(all_ms, 95)),
            "first_chunk_ms_excluded_mean": float(np.mean(all_ms[1:])) if len(all_ms) > 1 else None,
        },
        "expert": {
            "success_rate": float(np.mean([r[0] for r in ex])),
            "mean_episode_time_s": float(np.mean([r[1] for r in ex])),
            "per_step_ms_mean": float(np.mean([r[2] for r in ex])),
        },
    }
    (out / "eval_summary.json").write_text(json.dumps(summary, indent=1))
    (out / "eval_episodes.json").write_text(json.dumps(results, indent=1))
    p, e = summary["policy"], summary["expert"]
    print("\n                    success   mean episode   latency")
    print(f"SmolVLA (CPU)       {100 * p['success_rate']:5.1f} %   {p['mean_episode_time_s']:6.2f} s     "
          f"{p['chunk_latency_ms_mean']:.0f} ms/chunk (p50 {p['chunk_latency_ms_p50']:.0f}, p95 {p['chunk_latency_ms_p95']:.0f})")
    print(f"scripted expert     {100 * e['success_rate']:5.1f} %   {e['mean_episode_time_s']:6.2f} s     "
          f"{e['per_step_ms_mean']:.2f} ms/step (IK)")
    print(f"wrote {out / 'eval_summary.json'}")


if __name__ == "__main__":
    main()
