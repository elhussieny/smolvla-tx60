"""Robustness of a fine-tuned SmolVLA checkpoint under distribution shift (CPU inference).

    python robustness_eval.py --preview                       # one front|wrist image per condition
    python robustness_eval.py --checkpoint ~/smolvla_tx60_runs/modal/pretrained_model
    python robustness_eval.py --checkpoint ... --conditions pos_ood,yaw_ood --episodes 30

Training distribution: 40 mm red cube on the fixture, centre +-50 mm (x, y), yaw +-30 deg; fixed
lighting, colours, cameras, bin position; no other objects. Each condition below changes one factor
(the training env and its XML are not modified; shifts are applied to a copy of the compiled model).
The same seeds are used for every condition. Results are cached per condition, so the script can be
re-run / resumed; `--force` recomputes.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

import tx60_env as E
from scene import GRIP_OPEN_MAX
from tx60_env import TASK, TX60PickPlaceEnv

HERE = Path(__file__).resolve().parent


@dataclass
class Shift:
    group: str
    desc: str
    pos_ring_mm: tuple | None = None      # (lo, hi): each axis in [-hi, hi], outside the +-lo square
    yaw_ring_deg: tuple | None = None     # (lo, hi): |yaw| in [lo, hi]
    light_scale: float = 1.0
    light_dir: tuple | None = None        # new direction of the main (shadow-casting) light
    part_rgba: tuple | None = None
    table_rgba: tuple | None = None
    cam_shift_m: tuple | None = None      # front camera translation (world frame)
    cam_yaw_deg: float = 0.0              # front camera rotation about the world z axis
    n_distractors: int = 0
    part_half: float = E.PART_HALF
    bin_shift_m: tuple = (0.0, 0.0)
    extra: dict = field(default_factory=dict)


CONDITIONS: dict[str, Shift] = {
    "nominal":      Shift("baseline", "training distribution"),
    "pos_ood":      Shift("geometry", "part offset 50-80 mm (training: <= 50 mm)", pos_ring_mm=(50, 80)),
    "yaw_ood":      Shift("geometry", "part yaw 30-45 deg (training: <= 30 deg)", yaw_ring_deg=(30, 45)),
    "part_30mm":    Shift("geometry", "30 mm cube (training: 40 mm)", part_half=0.015),
    "part_50mm":    Shift("geometry", "50 mm cube (training: 40 mm)", part_half=0.025),
    "bin_shift":    Shift("geometry", "bin moved 100 mm in +y", bin_shift_m=(0.0, 0.10)),
    "light_dim":    Shift("appearance", "all lights x0.45", light_scale=0.45),
    "light_bright": Shift("appearance", "all lights x1.6", light_scale=1.6),
    "light_side":   Shift("appearance", "main light from the side (shadows move)", light_dir=(0.7, -0.3, -0.65)),
    "part_green":   Shift("appearance", "green part (training: red)", part_rgba=(0.15, 0.65, 0.2, 1)),
    "table_dark":   Shift("appearance", "dark table top", table_rgba=(0.3, 0.22, 0.15, 1)),
    "cam_shift":    Shift("camera", "front camera moved 3 cm (x, y, -z) and turned 3 deg",
                          cam_shift_m=(0.03, 0.03, -0.03), cam_yaw_deg=3.0),
    "distractors":  Shift("clutter", "2 extra cubes (yellow, green) on the table", n_distractors=2),
}
DISTRACTOR_RGBA = [(0.9, 0.8, 0.1, 1), (0.15, 0.65, 0.2, 1), (0.6, 0.6, 0.6, 1)]


class ShiftedEnv(TX60PickPlaceEnv):
    def __init__(self, shift: Shift, **kw):
        self.shift = shift
        super().__init__(spec_hook=self._spec_hook, **kw)
        m, s = self.model, shift
        self.bin_xy = E.BIN_XY + np.array(s.bin_shift_m)
        self.dist_qadr = [m.joint(f"distractor_{i}_joint").qposadr[0] for i in range(s.n_distractors)]
        if s.light_scale != 1.0:
            m.light_diffuse[:] *= s.light_scale
            m.light_specular[:] *= s.light_scale
            m.vis.headlight.diffuse[:] = np.clip(np.array(m.vis.headlight.diffuse) * s.light_scale, 0, 1)
            m.vis.headlight.ambient[:] = np.clip(np.array(m.vis.headlight.ambient) * s.light_scale, 0, 1)
        if s.light_dir is not None:
            d = np.array(s.light_dir, float)
            m.light_dir[0] = d / np.linalg.norm(d)
        if s.part_rgba is not None:
            m.mat_rgba[m.material("part").id] = s.part_rgba
        if s.table_rgba is not None:
            m.mat_rgba[m.material("table").id] = s.table_rgba
        if s.cam_shift_m is not None or s.cam_yaw_deg:
            cid = m.camera("front").id
            if s.cam_shift_m is not None:
                m.cam_pos[cid] += np.array(s.cam_shift_m)
            if s.cam_yaw_deg:
                a = np.radians(s.cam_yaw_deg)
                qz = np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])
                q = np.zeros(4)
                mujoco.mju_mulQuat(q, qz, m.cam_quat[cid].copy())
                m.cam_quat[cid] = q

    def _spec_hook(self, spec: mujoco.MjSpec):
        s = self.shift
        if s.part_half != E.PART_HALF:
            spec.geom("part_geom").size = [s.part_half] * 3
        if any(s.bin_shift_m):
            b = spec.body("bin")
            b.pos = np.array(b.pos) + np.array([*s.bin_shift_m, 0.0])
        for i in range(s.n_distractors):
            b = spec.worldbody.add_body(name=f"distractor_{i}", pos=[0.7, -0.2 + 0.2 * i, 0.3])
            b.add_freejoint(name=f"distractor_{i}_joint")
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02] * 3, mass=0.15,
                       rgba=DISTRACTOR_RGBA[i % len(DISTRACTOR_RGBA)], condim=4, friction=[1, 0.005, 0.0001])

    def _sample_part(self):
        s, rng = self.shift, self.rng
        if s.pos_ring_mm is None:
            off = rng.uniform(-self.pos_range, self.pos_range, 2)
        else:
            lo, hi = np.array(s.pos_ring_mm) / 1000
            while True:
                off = rng.uniform(-hi, hi, 2)
                if np.max(np.abs(off)) > lo:
                    break
        if s.yaw_ring_deg is None:
            yaw = rng.uniform(-self.yaw_range, self.yaw_range)
        else:
            yaw = rng.choice([-1, 1]) * np.radians(rng.uniform(*s.yaw_ring_deg))
        return E.FIXTURE_XY + off, yaw

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        m, d, s = self.model, self.data, self.shift
        mujoco.mj_resetData(m, d)
        d.qpos[self.qadr] = self.home_q
        xy, yaw = self._sample_part()
        a = self.part_qadr
        d.qpos[a:a + 3] = [xy[0], xy[1], E.TABLE_Z + 0.01 + s.part_half + 0.001]
        d.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        # distractors: in front of the fixture/bin row (x 0.62-0.74), apart from each other
        placed = []
        for qa in self.dist_qadr:
            while True:
                p = np.array([self.rng.uniform(0.62, 0.74), self.rng.uniform(-0.28, 0.28)])
                if all(np.linalg.norm(p - q) > 0.08 for q in placed):
                    break
            placed.append(p)
            dyaw = self.rng.uniform(-np.pi, np.pi)
            d.qpos[qa:qa + 3] = [p[0], p[1], E.TABLE_Z + 0.02 + 0.001]
            d.qpos[qa + 3:qa + 7] = [np.cos(dyaw / 2), 0, 0, np.sin(dyaw / 2)]
        self.cmd = np.concatenate([self.home_q, [GRIP_OPEN_MAX]])
        self._apply_ctrl(self.cmd)
        mujoco.mj_forward(m, d)
        for _ in range(100):
            mujoco.mj_step(m, d)
        self.steps = 0
        self.part_yaw0 = yaw
        return self.get_obs(), {"task": TASK, "part_xy": xy, "part_yaw": yaw}

    def is_success(self) -> bool:
        p, _ = self.part_pose()
        h = self.shift.part_half
        inside = (np.all(np.abs(p[:2] - self.bin_xy) < E.BIN_INNER_HALF - h + 0.005)
                  and E.TABLE_Z < p[2] < E.BIN_RIM_Z)
        released = self.gripper_opening() > 0.05 and not self.fingers_touch_part()
        at_rest = np.linalg.norm(self.data.qvel[self.part_dofadr:self.part_dofadr + 3]) < 0.05
        return bool(inside and released and at_rest)


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def preview(names, out: Path):
    import imageio.v2 as imageio
    out.mkdir(parents=True, exist_ok=True)
    for n in names:
        env = ShiftedEnv(CONDITIONS[n])
        obs, info = env.reset(seed=1055397)
        img = np.concatenate([obs["observation.images.front"], obs["observation.images.wrist"]], 1)
        imageio.imwrite(out / f"{n}.png", img)
        env.close()
        print(f"{n:13s} part xy {np.round(info['part_xy'], 3)}, yaw {np.degrees(info['part_yaw']):6.1f} deg"
              f"  -> {out / (n + '.png')}")


def plot(rows, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [r["condition"] for r in rows][::-1]
    rate = np.array([r["success_rate"] for r in rows][::-1]) * 100
    lo = np.array([r["ci95"][0] for r in rows][::-1]) * 100
    hi = np.array([r["ci95"][1] for r in rows][::-1]) * 100
    fig, ax = plt.subplots(figsize=(6.5, 0.38 * len(rows) + 1.0), constrained_layout=True)
    y = np.arange(len(rows))
    ax.barh(y, rate, height=0.6, color="#3b5b8c")
    ax.errorbar(rate, y, xerr=[rate - lo, hi - rate], fmt="none", ecolor="#1f1f1e", elinewidth=1, capsize=2)
    for yi, r in zip(y, rate):
        ax.text(min(r + 2, 101), yi, f"{r:.0f}%", va="center", fontsize=8, color="#1f1f1e")
    ax.set_yticks(y, names, fontsize=9)
    ax.set_xlim(0, 110)
    ax.set_xlabel("success rate (%), 95% Wilson interval")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=.3)
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint")
    ap.add_argument("--conditions", default="all", help="comma list or 'all': " + ",".join(CONDITIONS))
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1055397)
    ap.add_argument("--n_action_steps", type=int, default=25)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--n_videos", type=int, default=2, help="per condition, for successes and failures each")
    ap.add_argument("--out", default=str(HERE / "outputs" / "robustness"))
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    names = list(CONDITIONS) if args.conditions == "all" else args.conditions.split(",")
    out = Path(args.out)
    if args.preview:
        preview(names, out / "preview")
        return
    if not args.checkpoint:
        ap.error("--checkpoint is required (unless --preview)")

    import torch
    from eval_cpu import load_policy, run_policy_episode, save_video
    torch.set_num_threads(args.threads)
    policy, pre, post = load_policy(args.checkpoint, args.n_action_steps)
    seeds = [args.seed + i for i in range(args.episodes)]
    print(f"{len(names)} conditions x {len(seeds)} episodes, {args.threads} threads", flush=True)

    for n in names:
        res_path = out / n / "result.json"
        if res_path.exists() and not args.force:
            print(f"{n}: cached", flush=True)
            continue
        env = ShiftedEnv(CONDITIONS[n])
        eps, n_s, n_f, t0 = [], 0, 0, time.time()
        for s in seeds:
            keep = n_s < args.n_videos or n_f < args.n_videos
            ok, t_ep, ms, frames = run_policy_episode(env, policy, pre, post, s, keep)
            eps.append(dict(seed=s, success=bool(ok), time_s=t_ep, chunk_ms_mean=float(np.mean(ms))))
            if frames is not None:
                if ok and n_s < args.n_videos:
                    save_video(frames, out / n / f"success_{n_s}_seed{s}.mp4"); n_s += 1
                elif not ok and n_f < args.n_videos:
                    save_video(frames, out / n / f"failure_{n_f}_seed{s}.mp4"); n_f += 1
        env.close()
        k = sum(e["success"] for e in eps)
        succ_t = [e["time_s"] for e in eps if e["success"]]
        r = dict(condition=n, group=CONDITIONS[n].group, desc=CONDITIONS[n].desc, episodes=len(eps),
                 successes=k, success_rate=k / len(eps), ci95=wilson(k, len(eps)),
                 mean_time_success_s=float(np.mean(succ_t)) if succ_t else None,
                 chunk_ms_mean=float(np.mean([e["chunk_ms_mean"] for e in eps])),
                 seeds=[seeds[0], seeds[-1]], wall_s=time.time() - t0, per_episode=eps)
        res_path.parent.mkdir(parents=True, exist_ok=True)
        res_path.write_text(json.dumps(r, indent=1))
        print(f"{n:13s} {k:2d}/{len(eps)} = {100 * k / len(eps):5.1f} %  (95% CI {100 * r['ci95'][0]:.0f}-"
              f"{100 * r['ci95'][1]:.0f})  {r['desc']}  [{r['wall_s'] / 60:.1f} min]", flush=True)

    rows = [json.loads((out / n / "result.json").read_text()) for n in CONDITIONS if (out / n / "result.json").exists()]
    lines = ["| condition | change | success | 95% CI | mean time (successes) |", "|---|---|---|---|---|"]
    for r in rows:
        t = f"{r['mean_time_success_s']:.2f} s" if r["mean_time_success_s"] else "-"
        lines.append(f"| {r['condition']} | {r['desc']} | {r['successes']}/{r['episodes']} "
                     f"({100 * r['success_rate']:.0f} %) | {100 * r['ci95'][0]:.0f}-{100 * r['ci95'][1]:.0f} % | {t} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    (out / "summary.json").write_text(json.dumps([{k: v for k, v in r.items() if k != "per_episode"} for r in rows], indent=1))
    plot(rows, out / "robustness.png")
    print("\n".join(lines))
    print(f"wrote {out / 'summary.md'}, {out / 'robustness.png'}")


if __name__ == "__main__":
    main()
