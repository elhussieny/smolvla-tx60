"""Scripted pick-and-place expert for TX60PickPlaceEnv.

Cartesian waypoints for the TCP (tool pointing down), min-jerk interpolation between them, and
damped-least-squares IK on the flange site each control step:
    approach above part -> descend -> close gripper -> lift -> move over bin -> lower -> release -> retreat
The expert reads the true part pose from the simulator (privileged), adds per-episode noise to the
waypoints and timing and small per-step joint noise, and outputs 7-D absolute joint targets.

    python expert.py --episodes 50          # success-rate check (no rendering)
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from ik import tool_down_rotation
from tx60_env import (BIN_RIM_Z, BIN_XY, GRIP_OPEN_MAX, PART_Z0, TCP_OFFSET, TX60PickPlaceEnv)

CLOSED = 0.0  # commanded opening when grasping (the part stops the fingers at 40 mm)


def min_jerk(s):
    s = np.clip(s, 0.0, 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def wrap_near(angle, ref, period=np.pi / 2):
    """angle + k*period closest to ref (cube: period pi/2, i.e. 4 equivalent grasp yaws)."""
    k = np.round((ref - angle) / period)
    return angle + k * period


class ScriptedExpert:
    def __init__(self, env: TX60PickPlaceEnv, noise: bool = True, rng=None):
        self.env = env
        self.noise = noise
        self.rng = rng if rng is not None else np.random.default_rng()

    def reset(self):
        env, r = self.env, self.rng
        n = (lambda s: r.normal(0, s)) if self.noise else (lambda s: 0.0)
        p, _ = env.part_pose()
        # home tool yaw is pi (joint_6 ~ 0); grasp at the equivalent yaw closest to it
        period = getattr(env, "grasp_period", np.pi / 2)  # None: rotationally symmetric part
        yaw = np.pi if period is None else wrap_near(env.part_yaw0, np.pi, period)
        tcp0 = env.tcp_pos()
        hover = 0.10 + n(0.01)
        grasp = np.array([p[0] + n(0.002), p[1] + n(0.002), PART_Z0 + n(0.002)])
        above_part = grasp + [0, 0, hover]
        lift = grasp + [0, 0, 0.16 + n(0.01)]
        bin_xy = BIN_XY + np.array([n(0.008), n(0.008)])
        over_bin = np.array([bin_xy[0], bin_xy[1], BIN_RIM_Z + 0.09 + n(0.01)])
        drop = np.array([bin_xy[0], bin_xy[1], BIN_RIM_Z + 0.03 + n(0.004)])
        retreat = drop + [0, 0, 0.12]
        ts = (lambda base: base * (1.0 + (r.uniform(-0.15, 0.15) if self.noise else 0.0)))
        # (duration, tcp_from, tcp_to, yaw_from, yaw_to, gripper)
        self.plan = [
            (ts(1.6), tcp0, above_part, np.pi, yaw, GRIP_OPEN_MAX),
            (ts(1.0), above_part, grasp, yaw, yaw, GRIP_OPEN_MAX),
            (ts(0.6), grasp, grasp, yaw, yaw, CLOSED),
            (ts(1.0), grasp, lift, yaw, yaw, CLOSED),
            (ts(1.6), lift, over_bin, yaw, yaw, CLOSED),
            (ts(0.6), over_bin, drop, yaw, yaw, CLOSED),
            (ts(0.6), drop, drop, yaw, yaw, GRIP_OPEN_MAX),
            (ts(0.8), drop, retreat, yaw, yaw, GRIP_OPEN_MAX),
        ]
        self.t_end = np.cumsum([s[0] for s in self.plan])
        self.t = 0.0
        self.q = env.joint_angles()

    def target(self, t):
        i = int(np.searchsorted(self.t_end, t, side="right"))
        if i >= len(self.plan):
            _, _, p, _, yaw, g = self.plan[-1]
            return p, yaw, g
        dur, p0, p1, y0, y1, g = self.plan[i]
        s = min_jerk((t - (self.t_end[i] - dur)) / dur)
        return p0 + (p1 - p0) * s, y0 + (y1 - y0) * s, g

    def act(self, obs=None) -> np.ndarray:
        self.t += self.env.dt
        p, yaw, g = self.target(self.t)
        R = tool_down_rotation(yaw)
        q, err = self.env.ik.solve(p - R[:, 2] * TCP_OFFSET, R, self.q, iters=50)
        self.q = q
        if self.noise:
            q = q + self.rng.normal(0, 0.002, 6)  # ~0.1 deg joint noise
        return np.concatenate([q, [g]]).astype(np.float32)

    @property
    def done(self):
        return self.t >= self.t_end[-1]


def run_episode(env, expert, seed, render=False, max_extra_s=2.0):
    """Roll out the expert. Returns (success, steps, frames list or None)."""
    obs, info = env.reset(seed=seed)
    expert.reset()
    frames = [] if render else None
    for k in range(env.max_steps):
        a = expert.act(obs)
        obs, rew, term, trunc, info = env.step(a)
        if frames is not None:
            frames.append(obs)
        if term or trunc:
            return info["is_success"], k + 1, frames
        if expert.done and expert.t > expert.t_end[-1] + max_extra_s:
            break
    return env.is_success(), k + 1, frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=10_000)
    args = ap.parse_args()
    env = TX60PickPlaceEnv(render=False)
    expert = ScriptedExpert(env, rng=np.random.default_rng(args.seed))
    ok, lens, fails = 0, [], []
    t0 = time.time()
    for e in range(args.episodes):
        s, n, _ = run_episode(env, expert, seed=args.seed + e)
        ok += s
        lens.append(n)
        if not s:
            p, _ = env.part_pose()
            fails.append((args.seed + e, np.round(p, 3).tolist()))
    print(f"expert success {ok}/{args.episodes} = {100 * ok / args.episodes:.1f}%  "
          f"mean episode {np.mean(lens) / env.fps:.2f} s  ({time.time() - t0:.1f} s wall)")
    for f in fails:
        print("  failed seed", f[0], "part at", f[1])


if __name__ == "__main__":
    main()
