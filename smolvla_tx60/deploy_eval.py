"""Deployment-realistic CPU evaluation: synchronous wall-clock and asynchronous execution with delay.

The original evaluation (eval_cpu.py, eval_multi.py) paused the simulation during inference. This script
keeps that mode ("sync") but also reports the wall-clock time, and adds asynchronous execution, in which
the robot keeps moving while the next chunk is computed from an observation that is already old when the
chunk arrives:

  * a query is issued every H_e control steps (H_e = 25 = 1.25 s), from the observation of that step;
  * the chunk arrives d steps later; until then, the robot continues the previous chunk (or holds its
    last command if that chunk is used up, a "stall"); only one query is in flight at a time;
  * delay "fixed:<d>" uses a fixed d; delay "measured" uses d = ceil(t_inf / dt) with the inference
    time t_inf measured on this CPU for that query (latency in the loop);
  * switch "compensated": the new chunk starts at index m, the number of actions the arm executed between
    the query and the arrival (m = d when the previous chunk lasts, m < d when the arm stalled), i.e. at
    the action the policy planned for the arm's current progress; switch "naive": it starts at index 0,
    as if the arm had not moved. The first chunk of an episode always starts at index 0 (the arm is at
    rest while it waits).

With delay "fixed:0" the procedure is identical to the original synchronous evaluation.

For the three-object task, every episode also records which object the gripper approached when it first
closed near the table ("approached"), and which objects were lifted ("lifted"), so that selection errors
can be separated from grasp errors.

    python deploy_eval.py --task single --checkpoint CKPT --delay fixed:0  --episodes 50
    python deploy_eval.py --task multi  --checkpoint CKPT --delay measured --switch compensated
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SEEDS = {"single": 1_055_397, "multi": 2_055_397}   # the test seeds of the original evaluation
CHUNK = 50
LIFT_M = 0.03          # an object counts as lifted when it rises 30 mm above its resting height
CLOSE_CMD = 0.04       # gripper command below this = closing (open 0.08, part 0.04)
LOW_Z = 0.08           # ... with the TCP less than 80 mm above the table


def cpu_name() -> str:
    try:
        if platform.system() == "Darwin":
            import subprocess
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"]).decode().strip()
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:  # noqa: BLE001
        pass
    return platform.processor() or "unknown"


def make_env(task: str, render: bool = True):
    if task == "single":
        from tx60_env import TX60PickPlaceEnv
        return TX60PickPlaceEnv(render=render)
    from multi_env import TX60MultiEnv
    return TX60MultiEnv(render=render)


def to_batch(obs: dict, task: str) -> dict:
    b = {"observation.state": torch.from_numpy(obs["observation.state"]).float()[None]}
    for k in ("observation.images.front", "observation.images.wrist"):
        b[k] = torch.from_numpy(obs[k]).permute(2, 0, 1).float()[None] / 255.0
    b["task"] = [task]
    return b


def infer(policy, pre, post, obs, task):
    t0 = time.perf_counter()
    with torch.inference_mode():
        a = post(policy.predict_action_chunk(pre(to_batch(obs, task))))
    return a[0].float().cpu().numpy(), time.perf_counter() - t0


def run_episode(env, policy, pre, post, seed, target, delay, switch, he, trace_objects, rep=0):
    import tx60_env as E
    torch.manual_seed(seed + 7_919 * rep)   # flow-matching noise; rep > 0 = repeated evaluation
    if target is None:
        obs, info = env.reset(seed=seed)
    else:
        obs, info = env.reset(seed=seed, target=target)
    policy.reset(); pre.reset(); post.reset()
    task = info["task"]
    dt = env.dt
    obj_adr = getattr(env, "obj_qadr", [env.part_qadr])
    z_rest = [env.data.qpos[a + 2] for a in obj_adr]
    lifted = [False] * len(obj_adr)
    approached, approach_dist, approach_step = None, None, None

    wall0 = time.perf_counter()
    chunk, idx = None, 0
    pending = None                  # (arrival step, chunk, start index)
    last_query = None
    lat, delays, stalls = [], [], 0
    moved = 0                       # actions executed since the last query
    ok, k = False, 0
    while k < env.max_steps:
        if pending is None and (last_query is None or k - last_query >= he):
            c, t = infer(policy, pre, post, obs, task)
            lat.append(t)
            d = delay if isinstance(delay, int) else math.ceil(t / dt - 1e-9)
            delays.append(d)
            pending = (k + d, c)
            last_query = k
            moved = 0
        if pending is not None and k >= pending[0]:
            first = chunk is None
            chunk = pending[1]
            idx = 0 if (switch == "naive" or first) else min(moved, CHUNK)
            pending = None
        if chunk is None or idx >= CHUNK:
            a = env.cmd.copy()
            stalls += 1
        else:
            a = chunk[idx]
            idx += 1
            moved += 1
        obs, _, term, trunc, inf = env.step(a)
        k += 1
        if trace_objects:
            tcp = env.tcp_pos()
            for i, adr in enumerate(obj_adr):
                if env.data.qpos[adr + 2] > z_rest[i] + LIFT_M:
                    lifted[i] = True
            if approached is None and a[6] < CLOSE_CMD and tcp[2] < E.TABLE_Z + LOW_Z:
                dist = [float(np.linalg.norm(tcp[:2] - env.data.qpos[adr:adr + 2])) for adr in obj_adr]
                approached, approach_dist, approach_step = int(np.argmin(dist)), float(min(dist)), k
        if term or trunc:
            ok = bool(inf["is_success"])
            break
    wall = time.perf_counter() - wall0
    r = dict(seed=seed, success=ok, steps=k, sim_time_s=k * dt, wall_time_s=wall,
             sync_robot_time_s=k * dt + float(np.sum(lat)),   # robot idle during every inference
             inference_s=lat, delay_steps=delays, stall_steps=stalls)
    if target is not None:
        r.update(target=int(target), wrong_object=bool(env.wrong_object_in_bin()))
    if trace_objects:
        r.update(approached=approached, approach_dist_m=approach_dist, approach_step=approach_step,
                 lifted=[i for i, x in enumerate(lifted) if x])
    return r


def classify(r: dict) -> str:
    """Outcome category of a three-object episode."""
    t = r["target"]
    if r["success"]:
        return "success"
    if r["approached"] is None:
        return "no_grasp_attempt"
    if r["approached"] != t:
        return "wrong_selection"          # closed the gripper at a non-target object
    if t not in r["lifted"]:
        return "missed_grasp"             # right object, but not lifted
    return "dropped_or_misplaced"         # right object lifted, not placed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["single", "multi"], required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--first", type=int, default=0, help="index of the first episode (for slicing)")
    ap.add_argument("--delay", default="fixed:0", help="fixed:<steps> or measured")
    ap.add_argument("--switch", choices=["compensated", "naive"], default="compensated")
    ap.add_argument("--he", type=int, default=25, help="actions per chunk between queries")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--rep", type=int, default=0, help="noise repetition index (same layouts)")
    ap.add_argument("--out", required=True, help="output json")
    args = ap.parse_args()
    run(args)


def run(args) -> dict:
    from eval_cpu import load_policy, physical_cores
    torch.set_num_threads(args.threads or physical_cores())
    n = args.episodes or (50 if args.task == "single" else 60)
    delay = "measured" if args.delay == "measured" else int(args.delay.split(":")[1])
    env = make_env(args.task)
    policy, pre, post = load_policy(args.checkpoint, args.he)
    eps = []
    for e in range(args.first, args.first + n):
        seed = SEEDS[args.task] + e
        tgt = None if args.task == "single" else e % 3
        r = run_episode(env, policy, pre, post, seed, tgt, delay, args.switch, args.he,
                        trace_objects=args.task == "multi", rep=getattr(args, "rep", 0))
        r["episode"] = e
        if args.task == "multi":
            r["category"] = classify(r)
        eps.append(r)
        print(f"[{e}] seed {seed} {'success' if r['success'] else 'fail   '} sim {r['sim_time_s']:.2f} s "
              f"wall {r['wall_time_s']:.2f} s inf {np.mean(r['inference_s']):.3f} s d {r['delay_steps']} "
              f"{r.get('category', '')}", flush=True)
    res = dict(task=args.task, checkpoint=args.checkpoint, delay=args.delay, switch=args.switch, he=args.he, rep=getattr(args, "rep", 0),
               threads=torch.get_num_threads(), cpu=cpu_name(), machine=platform.machine(),
               torch=torch.__version__, episodes=eps)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
