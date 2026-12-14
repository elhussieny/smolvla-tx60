"""Segments driven by the fine-tuned policy: CPU inference, results, robustness chart and clip grids.

    python segments_policy.py --checkpoint ~/smolvla_tx60_runs/modal/pretrained_model [segments...]
"""
from __future__ import annotations

import argparse
import json
import time

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

from vcommon import (ACCENT, BAD, BG, FG, FPS, GOOD, H, HERE, MUTED, ROOT, W, Recorder, Writer, badge, blank,
                     caption, chip, font, free_camera, inset, panel, text)

BUILD = HERE / "build"
ROB = ROOT / "outputs" / "robustness"
POLICY = None


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def get_policy(ckpt, threads):
    global POLICY
    if POLICY is None:
        from eval_cpu import load_policy
        torch.set_num_threads(threads)
        POLICY = load_policy(ckpt, 25)
    return POLICY


def rollout(env, rec, seed, on_chunk=None, hold=1.2):
    """Run the policy with recording; returns success."""
    from eval_cpu import to_batch
    from lerobot.utils.constants import ACTION
    policy, pre, post = POLICY
    obs, _ = env.reset(seed=seed)
    torch.manual_seed(seed)
    policy.reset(); pre.reset(); post.reset()
    rec.state.update(chunks=0, latency=None, flash_t=-1, done=None)
    rec.start(obs)
    ok = False
    for _ in range(env.max_steps):
        new = len(policy._queues[ACTION]) == 0
        t0 = time.perf_counter()
        with torch.inference_mode():
            a = post(policy.select_action(pre(to_batch(obs))))
        if new:
            rec.state["chunks"] += 1
            rec.state["latency"] = 1e3 * (time.perf_counter() - t0)
            rec.state["flash_t"] = env.data.time
        obs, _, term, trunc, info = env.step(a.squeeze(0).cpu().numpy())
        if term or trunc:
            ok = bool(info["is_success"])
            break
    rec.state["done"] = ok
    rec.idle(hold)
    return ok


# ---------------------------------------------------------------- 6 CPU inference
def seg_inference(out, seeds=(1055397, 1055402)):
    from tx60_env import TX60PickPlaceEnv
    env = TX60PickPlaceEnv()
    wr = Writer(out)

    def overlay(img, rec):
        st = rec.state
        chip(img, "6 · CPU inference")
        inset(img, {"front": rec.obs["observation.images.front"], "wrist": rec.obs["observation.images.wrist"]})
        fresh = rec.env.data.time - st["flash_t"] < 0.35
        dr = panel(img, (24, 84, 400, 214), fill=(10, 14, 18, 205))
        text(dr, (44, 112), "SmolVLA policy, CPU only", 21, FG, "demi", "lm")
        text(dr, (44, 148), f"action chunk #{st['chunks']}", 20, ACCENT if fresh else FG, "medium", "lm")
        if st["latency"] is not None:
            text(dr, (44, 182), f"inference {st['latency'] / 1000:.2f} s for 50 actions", 20, MUTED, "medium", "lm")
        if fresh:
            ImageDraw.Draw(img).rectangle((2, 2, W - 3, H - 3), outline=ACCENT, width=4)
        caption(img, [f"Fine-tuned SmolVLA running on a laptop CPU (Apple M3 Pro, float32, "
                      f"{torch.get_num_threads()} threads)",
                      "it predicts 50 actions per query and executes 25 (1.25 s) before re-planning"])
        if st["done"] is not None:
            badge(img, st["done"], xy=(W - 24, H - 140))

    rec = Recorder(env, wr, lambda k: free_camera([0.45, 0.0, 0.27], 1.3, 140 + 0.5 * k / FPS, -24), overlay)
    res = [rollout(env, rec, s) for s in seeds]
    env.close()
    print("inference episodes:", res)
    return wr.close()


def seg_results(out):
    s = json.loads((ROOT / "outputs" / "eval_modal15k" / "eval_summary.json").read_text())
    p, e = s["policy"], s["expert"]
    rows = [("", "success", "mean episode", "compute"),
            ("SmolVLA (CPU)", f"{100 * p['success_rate']:.0f}%  (50/50)", f"{p['mean_episode_time_s']:.2f} s",
             f"{p['chunk_latency_ms_mean'] / 1000:.2f} s / chunk"),
            ("Scripted expert", f"{100 * e['success_rate']:.0f}%  (50/50)", f"{e['mean_episode_time_s']:.2f} s",
             f"{e['per_step_ms_mean']:.2f} ms / step"),
            ("200-step CPU smoke run", "0%  (0/50)", "timeout", "1.08 s / chunk")]
    wr = Writer(out)
    for k in range(int(7.0 * FPS)):
        t = k / FPS
        img = blank()
        chip(img, "6 · CPU inference")
        d = ImageDraw.Draw(img)
        text(d, (W // 2, 140), "50 unseen random episodes, evaluated on the CPU", 34, FG, "bold", "mm")
        xs = [120, 520, 760, 1000]
        for i, r in enumerate(rows):
            al = ease((t - 0.3 - 0.5 * i) / 0.5)
            y = 250 + 80 * i
            if i == 1:
                d.rounded_rectangle((100, y - 32, W - 100, y + 32), radius=12,
                                    fill=tuple(int(BG[j] + ((40, 34, 12)[j] - BG[j]) * al) for j in range(3)))
            for j, c in enumerate(r):
                col = MUTED if i == 0 else (ACCENT if (i == 1 and j == 1) else FG)
                col = tuple(int(BG[q] + (col[q] - BG[q]) * al) for q in range(3))
                text(d, (xs[j], y), c, 20 if i == 0 else 26, col, "demi" if i in (0, 1) else "medium", "lm")
        al = ease((t - 2.8) / 0.6)
        c = tuple(int(BG[q] + (MUTED[q] - BG[q]) * al) for q in range(3))
        text(d, (W // 2, 600), "Inference (0.93 s) is shorter than the 1.25 s re-planning interval, so the policy "
             "can run in real time at 20 Hz", 21, c, "medium", "mm")
        text(d, (W // 2, 636), "The expert reads the true part pose; the policy only sees the two camera images",
             21, c, "medium", "mm")
        wr.add(img)
    return wr.close()


# ---------------------------------------------------------------- 7 robustness
def _rows():
    import robustness_eval as R
    rows = []
    for n in R.CONDITIONS:
        f = ROB / n / "result.json"
        if f.exists():
            rows.append(json.loads(f.read_text()))
    return rows


LABEL = {"nominal": "training distribution", "pos_ood": "part offset 50–80 mm", "yaw_ood": "part yaw 30–45°",
         "part_30mm": "30 mm part", "part_50mm": "50 mm part", "bin_shift": "bin moved 100 mm",
         "light_dim": "lights dimmed ×0.45", "light_bright": "lights brighter ×1.6",
         "light_side": "light from the side", "part_green": "green part", "table_dark": "dark table",
         "cam_shift": "front camera moved 3 cm, 3°", "distractors": "2 distractor cubes"}


def seg_robust_chart(out):
    rows = _rows()
    wr = Writer(out)
    x0, x1 = 470, 1080
    y0, dy = 140, 35
    for k in range(int(10.0 * FPS)):
        t = k / FPS
        img = blank()
        chip(img, "7 · Robustness")
        d = ImageDraw.Draw(img)
        text(d, (W // 2, 100), "Distribution shift: one factor changed at a time, 30 episodes each", 28, FG, "bold",
             "mm")
        for v in (0, 50, 100):
            xx = x0 + (x1 - x0) * v / 100
            d.line((xx, y0 - 10, xx, y0 + dy * len(rows)), fill=(40, 46, 52), width=1)
            text(d, (xx, y0 + dy * len(rows) + 18), f"{v}%", 16, MUTED, "regular", "mm")
        for i, r in enumerate(rows):
            y = y0 + dy * i + dy / 2
            al = ease((t - 0.4 - 0.25 * i) / 0.5)
            rate = r["success_rate"] * al
            low = r["success_rate"] < 0.95
            col = (98, 160, 230) if not low else BAD
            text(d, (x0 - 16, y), LABEL.get(r["condition"], r["condition"]), 19, FG if not low else BAD,
                 "medium", "rm")
            d.rounded_rectangle((x0, y - 11, x0 + max(4, (x1 - x0) * rate), y + 11), radius=5, fill=col)
            if al > 0.95:
                lo, hi = r["ci95"]
                d.line((x0 + (x1 - x0) * lo, y, x0 + (x1 - x0) * hi, y), fill=FG, width=2)
                text(d, (x1 + 18, y), f"{r['successes']}/{r['episodes']}", 18, FG, "demi", "lm")
        al = ease((t - 5.0) / 0.6)
        c = tuple(int(BG[q] + (MUTED[q] - BG[q]) * al) for q in range(3))
        text(d, (W // 2, H - 26), "bars: success rate · lines: 95% confidence interval · red: below 95%", 18, c,
             "medium", "mm")
        wr.add(img)
    return wr.close()


def record_tile(cond, seed, path, want=None, tries=4, extra_seeds=()):
    """Record one 640x360 rollout under a shift. If `want` is set, try other seeds until the outcome
    matches (at most `tries`); the label always shows the actual outcome."""
    import robustness_eval as R
    seeds = [seed, *extra_seeds][:tries]
    ok = None
    for s in seeds:
        env = R.ShiftedEnv(R.CONDITIONS[cond])
        wr = Writer(path)
        cam = (lambda k: free_camera([0.45, 0.05, 0.25], 1.3, 148, -26))
        rec = Recorder(env, wr, cam, None, size=(640, 360))
        ok = rollout(env, rec, s, hold=1.0)
        wr.close()
        env.close()
        print(f"  tile {cond} seed {s}: {'success' if ok else 'failure'}", flush=True)
        if want is None or ok == want:
            return ok, s
    return ok, seeds[-1]


def seg_grid(out, title, tiles, section="7 · Robustness", target_s=12.0):
    """tiles: list of (cond, seed, want, extra_seeds)."""
    vids, meta = [], []
    for cond, seed, want, extra in tiles:
        p = BUILD / "tiles" / f"{cond}_{'ok' if want else 'fail'}.mp4"
        ok, s = record_tile(cond, seed, p, want, extra_seeds=extra)
        vids.append(imageio.mimread(p, memtest=False))
        meta.append((cond, ok))
    n = int(target_s * FPS)
    speeds = [max(1.0, len(v) / n) for v in vids]
    wr = Writer(out)
    pos = [(0, 40), (640, 40), (0, 380), (640, 380)]
    for k in range(n):
        img = blank()
        for j, v in enumerate(vids):
            f = Image.fromarray(v[min(int(k * speeds[j]), len(v) - 1)])
            img.paste(f, pos[j])
        d = ImageDraw.Draw(img)
        for j, (cond, ok) in enumerate(meta):
            x, y = pos[j]
            lab = LABEL.get(cond, cond) + (f"   ({speeds[j]:.1f}× speed)" if speeds[j] > 1.05 else "")
            dd = panel(img, (x + 12, y + 12, x + 26 + int(font(19, 'demi').getlength(lab)), y + 48),
                       fill=(10, 14, 18, 205), radius=10)
            text(dd, (x + 19, y + 30), lab, 19, FG, "demi", "lm")
            done = int(k * speeds[j]) >= len(vids[j]) - int(1.0 * FPS)
            if done:
                badge(img, ok, xy=(x + 628, y + 348), size=20)
        d = ImageDraw.Draw(img)
        d.rectangle((0, 0, W, 38), fill=BG)
        chip_img = img
        text(d, (W // 2, 20), title, 22, FG, "demi", "mm")
        del chip_img
        wr.add(img)
    return wr.close()


def failing_seeds(cond):
    r = json.loads((ROB / cond / "result.json").read_text())
    return [e["seed"] for e in r["per_episode"] if not e["success"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(__import__("pathlib").Path.home() /
                                             "smolvla_tx60_runs/modal/pretrained_model"))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("segments", nargs="*", default=["inference", "results", "robust_chart", "robust_ok",
                                                    "robust_fail"])
    a = ap.parse_args()
    get_policy(a.checkpoint, a.threads)
    for s in a.segments:
        t0 = time.time()
        if s == "inference":
            n = seg_inference(BUILD / "inference.mp4")
        elif s == "results":
            n = seg_results(BUILD / "results.mp4")
        elif s == "robust_chart":
            n = seg_robust_chart(BUILD / "robust_chart.mp4")
        elif s == "robust_ok":
            tiles = [("yaw_ood", 1055397, True, (1055398, 1055399)),
                     ("part_green", 1055397, True, (1055398,)),
                     ("light_dim", 1055398, True, (1055399,)),
                     ("part_50mm", 1055399, True, (1055400,))]
            n = seg_grid(BUILD / "robust_ok.mp4", "Holds up: unseen pose, colour, lighting and size", tiles)
        elif s == "robust_fail":
            rows = sorted([r for r in _rows() if r["success_rate"] < 1.0], key=lambda r: r["success_rate"])
            tiles = []
            for r in rows[:4]:
                fs = failing_seeds(r["condition"])
                tiles.append((r["condition"], fs[0], False, tuple(fs[1:4])))
            n = seg_grid(BUILD / "robust_fail.mp4", "Failure cases (the weakest conditions)", tiles)
        else:
            raise SystemExit(f"unknown segment {s}")
        print(f"{s}: {n} frames ({n / FPS:.1f} s) in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
