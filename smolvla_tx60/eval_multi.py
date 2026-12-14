"""CPU evaluation of a SmolVLA checkpoint on the three-object, language-conditioned task.

    python eval_multi.py --checkpoint ~/smolvla_tx60_runs/modal_multi/pretrained_model --episodes 60

Episode i targets object i % 3 (balanced). Reports, per named object: success, "wrong object" (a
non-target object ended in the bin), mean episode time; plus inference time per chunk, and the
scripted expert on the same seeds. Saves videos of 2 successes and 2 failures per object.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from eval_cpu import frame_of, load_policy, physical_cores, save_video
from expert import ScriptedExpert
from multi_env import OBJECTS, TX60MultiEnv

HERE = Path(__file__).resolve().parent


def to_batch(obs: dict, task: str) -> dict:
    b = {"observation.state": torch.from_numpy(obs["observation.state"]).float()[None]}
    for k in ("observation.images.front", "observation.images.wrist"):
        b[k] = torch.from_numpy(obs[k]).permute(2, 0, 1).float()[None] / 255.0
    b["task"] = [task]
    return b


def run_policy(env, policy, pre, post, seed, target, keep):
    from lerobot.utils.constants import ACTION
    obs, info = env.reset(seed=seed, target=target)
    policy.reset(); pre.reset(); post.reset()
    frames = [frame_of(obs)] if keep else None
    ms, ok = [], False
    for _ in range(env.max_steps):
        new = len(policy._queues[ACTION]) == 0
        t0 = time.perf_counter()
        with torch.inference_mode():
            a = post(policy.select_action(pre(to_batch(obs, info["task"]))))
        if new:
            ms.append(1e3 * (time.perf_counter() - t0))
        obs, _, term, trunc, inf = env.step(a.squeeze(0).cpu().numpy())
        if frames is not None:
            frames.append(frame_of(obs))
        if term or trunc:
            ok = bool(inf["is_success"])
            break
    return ok, env.wrong_object_in_bin(), env.steps / env.fps, ms, frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--seed", type=int, default=2_055_397)
    ap.add_argument("--n_action_steps", type=int, default=25)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--n_videos", type=int, default=2, help="per object, for successes and failures each")
    ap.add_argument("--out", default=str(HERE / "outputs" / "eval_multi"))
    args = ap.parse_args()

    torch.set_num_threads(args.threads or physical_cores())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = TX60MultiEnv()
    policy, pre, post = load_policy(args.checkpoint, args.n_action_steps)
    print(f"policy on cpu, {torch.get_num_threads()} threads; {args.episodes} episodes from seed {args.seed}",
          flush=True)
    res, vids = [], {(i, ok): 0 for i in range(3) for ok in (True, False)}
    for e in range(args.episodes):
        s, tgt = args.seed + e, e % 3
        keep = vids[(tgt, True)] < args.n_videos or vids[(tgt, False)] < args.n_videos
        ok, wrong, t, ms, frames = run_policy(env, policy, pre, post, s, tgt, keep)
        res.append(dict(seed=s, target=OBJECTS[tgt]["key"], success=ok, wrong_object=wrong, time_s=t, chunk_ms=ms))
        if frames is not None and vids[(tgt, ok)] < args.n_videos:
            tag = "success" if ok else "failure"
            save_video(frames, out / "videos" / f"{OBJECTS[tgt]['key']}_{tag}_{vids[(tgt, ok)]}_seed{s}.mp4")
            vids[(tgt, ok)] += 1
        print(f"[{e + 1:3d}/{args.episodes}] {OBJECTS[tgt]['name']:24s} {'success' if ok else 'fail   '}"
              f"{'  WRONG OBJECT' if wrong else ''}  {t:5.2f} s  {np.mean(ms):6.0f} ms/chunk", flush=True)

    # expert on the same seeds and targets
    ex_env = TX60MultiEnv(render=False)
    ex = ScriptedExpert(ex_env, rng=np.random.default_rng(12345))
    ex_ok = []
    for e in range(args.episodes):
        obs, _ = ex_env.reset(seed=args.seed + e, target=e % 3)
        ex.reset()
        for _ in range(ex_env.max_steps):
            obs, _, term, trunc, inf = ex_env.step(ex.act(obs))
            if term or trunc:
                break
        ex_ok.append(bool(inf["is_success"]))

    all_ms = np.concatenate([r["chunk_ms"] for r in res])
    summ = {"checkpoint": args.checkpoint, "episodes": args.episodes, "seed": args.seed,
            "threads": torch.get_num_threads(), "per_object": {},
            "success_rate": float(np.mean([r["success"] for r in res])),
            "wrong_object_rate": float(np.mean([r["wrong_object"] for r in res])),
            "chunk_ms_mean": float(all_ms.mean()), "chunk_ms_p95": float(np.percentile(all_ms, 95)),
            "expert_success_rate": float(np.mean(ex_ok))}
    print("\nobject                   success   wrong object   mean time (successes)")
    for o in OBJECTS:
        rr = [r for r in res if r["target"] == o["key"]]
        k = sum(r["success"] for r in rr)
        w = sum(r["wrong_object"] for r in rr)
        ts = [r["time_s"] for r in rr if r["success"]]
        summ["per_object"][o["key"]] = dict(success=k, wrong_object=w, episodes=len(rr),
                                            mean_time_s=float(np.mean(ts)) if ts else None)
        print(f"{o['name']:24s} {k:2d}/{len(rr):<2d}     {w:2d}/{len(rr):<2d}          "
              f"{np.mean(ts) if ts else float('nan'):.2f} s")
    print(f"total {100 * summ['success_rate']:.1f}%, wrong object {100 * summ['wrong_object_rate']:.1f}%, "
          f"{summ['chunk_ms_mean']:.0f} ms/chunk (p95 {summ['chunk_ms_p95']:.0f}); "
          f"expert {100 * summ['expert_success_rate']:.1f}%")
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    (out / "episodes.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
