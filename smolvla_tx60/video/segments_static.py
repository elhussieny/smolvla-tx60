"""Segments that need no policy: cover, robot, cell, VLA explainer, demonstrations, training, closing."""
from __future__ import annotations

import json
import re

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from vcommon import (ACCENT, BG, FG, FPS, GOOD, H, MUTED, ROOT, W, Recorder, Writer, blank, caption, chip,
                     font, free_camera, hi_res_renderer, inset, panel, text)

AUTHOR = "Haitham El-Hussieny"
TITLE = ["Fine-Tuning a Vision-Language-Action Model", "for Industrial Pick-and-Place"]
SUBTITLE = "SmolVLA on a Stäubli TX60 in MuJoCo  ·  trained in the cloud, deployed on a CPU"

JOINTS = ["A1", "A2", "A3", "A4", "A5", "A6"]
RANGES = ["±180°", "±127.5°", "±142.5°", "±270°", "+132.5 / −122.5°", "±270°"]
SPEEDS = ["435°/s", "410°/s", "540°/s", "995°/s", "1065°/s", "1445°/s"]


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def cell_still(seed=3, cam=None):
    from tx60_env import TX60PickPlaceEnv
    env = TX60PickPlaceEnv()
    env.reset(seed=seed)
    r = hi_res_renderer(env.model)
    r.update_scene(env.data, camera=cam or free_camera([0.42, 0.0, 0.28], 1.55, 148, -24))
    img = r.render()
    env.close()
    return img


# ---------------------------------------------------------------- 0 cover
def seg_cover(out):
    bg = Image.fromarray(cell_still(cam=free_camera([0.35, 0.05, 0.35], 1.75, 140, -18)))
    bg = Image.blend(bg, blank(BG), 0.62)
    wr = Writer(out)
    n = int(6.0 * FPS)
    for i in range(n):
        img = bg.copy()
        a = ease(i / (0.8 * FPS))
        d = panel(img, (90, 170, W - 90, 560), fill=(10, 14, 18, int(170 * a)), radius=22)
        col = lambda c: tuple(int(BG[j] + (c[j] - BG[j]) * a) for j in range(3))  # noqa: E731
        d.rectangle((130, 215, 136, 330), fill=col(ACCENT))
        text(d, (160, 240), TITLE[0], 46, col(FG), "bold", "lm")
        text(d, (160, 300), TITLE[1], 46, col(FG), "bold", "lm")
        text(d, (160, 370), SUBTITLE, 23, col(MUTED), "medium", "lm")
        b = ease((i - 0.7 * FPS) / (0.8 * FPS))
        colb = tuple(int(BG[j] + (FG[j] - BG[j]) * b) for j in range(3))
        text(d, (160, 460), AUTHOR, 38, colb, "demi", "lm")
        text(d, (160, 508), "Demo  ·  November 2026", 22, tuple(int(BG[j] + (MUTED[j] - BG[j]) * b) for j in range(3)),
             "regular", "lm")
        wr.add(img)
    return wr.close()


# ---------------------------------------------------------------- 1 robot alone
def seg_robot(out):
    m = mujoco.MjModel.from_xml_path(str(ROOT.parent / "mujoco" / "staubli_tx60" / "scene.xml"))
    d = mujoco.MjData(m)
    r = hi_res_renderer(m)
    qa = [m.joint(f"joint_{i}").qposadr[0] for i in range(1, 7)]
    amp = np.radians([90, 45, 60, 120, 75, 150])
    per = 2.4
    hold0, together = 1.5, 3.5
    T = hold0 + 6 * per + together
    wr = Writer(out)
    ready = np.radians([0, 25, 100, 0, 55, 0])
    for k in range(int(T * FPS)):
        t = k / FPS
        q = np.zeros(6)
        active = None
        if hold0 <= t < hold0 + 6 * per:
            j = int((t - hold0) // per)
            s = (t - hold0 - j * per) / per
            q[j] = amp[j] * np.sin(2 * np.pi * s) * ease(min(s, 1 - s) * 6)
            active = j
        elif t >= hold0 + 6 * per:
            q = ready * ease((t - hold0 - 6 * per) / 2.0)
        d.qpos[qa] = q
        mujoco.mj_forward(m, d)
        cam = free_camera([0.0, 0.0, 0.55], 2.15, 120 + 70 * t / T, -12)
        r.update_scene(d, camera=cam)
        img = Image.fromarray(r.render())
        chip(img, "1 · The robot")
        x0, y0, x1 = W - 470, 90, W - 30
        dr = panel(img, (x0, y0, x1, y0 + 440), fill=(10, 14, 18, 215))
        text(dr, (x0 + 24, y0 + 36), "Stäubli TX60  ·  6-axis arm", 26, FG, "bold", "lm")
        text(dr, (x0 + 24, y0 + 82), "axis", 18, MUTED, "demi", "lm")
        text(dr, (x0 + 110, y0 + 82), "range", 18, MUTED, "demi", "lm")
        text(dr, (x1 - 24, y0 + 82), "max speed", 18, MUTED, "demi", "rm")
        for i in range(6):
            y = y0 + 122 + i * 40
            on = active == i
            if on:
                dr.rounded_rectangle((x0 + 12, y - 18, x1 - 12, y + 18), radius=8, fill=(60, 48, 10))
            c = ACCENT if on else FG
            text(dr, (x0 + 24, y), JOINTS[i], 22, c, "demi", "lm")
            text(dr, (x0 + 110, y), RANGES[i], 22, c, "medium", "lm")
            text(dr, (x1 - 24, y), SPEEDS[i], 22, c, "medium", "rm")
        yb = y0 + 122 + 6 * 40 + 10
        dr.line((x0 + 24, yb, x1 - 24, yb), fill=(60, 66, 72), width=1)
        text(dr, (x0 + 24, yb + 30), "Reach 670 mm to the flange", 21, FG, "medium", "lm")
        text(dr, (x0 + 24, yb + 62), "Payload 3.5 kg  ·  zero pose = candle", 21, FG, "medium", "lm")
        caption(img, ["MuJoCo model of the TX60, built from the ROS description",
                      "(meshes, inertias and joint limits)" if active is None else
                      f"Moving axis {JOINTS[active]} on its own"])
        wr.add(img)
    return wr.close()


# ---------------------------------------------------------------- 2 cell
def seg_cell(out):
    from tx60_env import TX60PickPlaceEnv
    env = TX60PickPlaceEnv()
    obs, _ = env.reset(seed=3)
    r = hi_res_renderer(env.model)
    wr = Writer(out)
    T1 = 7.0
    for k in range(int(T1 * FPS)):
        t = k / FPS
        r.update_scene(env.data, camera=free_camera([0.42, 0.0, 0.27], 1.45 - 0.15 * t / T1, 110 + 75 * t / T1, -26))
        img = Image.fromarray(r.render())
        chip(img, "2 · The task")
        inset(img, {"front": obs["observation.images.front"], "wrist": obs["observation.images.wrist"]},
              title="two cameras, 256×256")
        lines = (["Table, fixture with a 40 mm part, and a bin 300 mm away",
                  "A two-finger gripper (one position actuator) is mounted on the flange"] if t < T1 / 2 else
                 ["Language instruction: “pick the part and place it in the bin”",
                  "Success = part in the bin and released, within 20 s"])
        caption(img, lines)
        wr.add(img)
    # randomisation montage, top-down on the fixture
    cam = free_camera([0.45, -0.16, 0.21], 0.62, 180, -58)
    for s in range(10):
        env.reset(seed=100 + s)
        r.update_scene(env.data, camera=cam)
        base = Image.fromarray(r.render())
        p, _ = env.part_pose()
        for _ in range(int(0.55 * FPS)):
            img = base.copy()
            chip(img, "2 · The task")
            caption(img, ["Every episode the part is randomised on the fixture",
                          f"±50 mm in x and y, ±30° yaw   (this one: {1000 * (p[0] - 0.45):+.0f} mm, "
                          f"{1000 * (p[1] + 0.15):+.0f} mm, {np.degrees(env.part_yaw0):+.0f}°)"])
            wr.add(img)
    env.close()
    return wr.close()


# ---------------------------------------------------------------- 3 VLA explainer
def _box(d, box, title, sub, color, a=1.0):
    if a <= 0:
        return
    mix = lambda c: tuple(int(BG[i] + (c[i] - BG[i]) * a) for i in range(3))  # noqa: E731
    d.rounded_rectangle(box, radius=16, outline=mix(color), width=3, fill=mix((24, 30, 37)))
    cx = (box[0] + box[2]) // 2
    text(d, (cx, box[1] + 34), title, 24, mix(FG), "bold", "mm")
    for i, s in enumerate(sub):
        text(d, (cx, box[1] + 70 + 28 * i), s, 18, mix(MUTED), "medium", "mm")


def _arrow(d, p0, p1, a=1.0):
    if a <= 0:
        return
    c = tuple(int(BG[i] + (ACCENT[i] - BG[i]) * a) for i in range(3))
    d.line((p0, p1), fill=c, width=4)
    v = np.array(p1, float) - p0
    v /= np.linalg.norm(v)
    n = np.array([-v[1], v[0]])
    tip = np.array(p1, float)
    d.polygon([tuple(tip), tuple(tip - 14 * v + 8 * n), tuple(tip - 14 * v - 8 * n)], fill=c)


def seg_vla(out):
    from tx60_env import TX60PickPlaceEnv
    env = TX60PickPlaceEnv()
    obs, _ = env.reset(seed=3)
    front = Image.fromarray(obs["observation.images.front"]).resize((120, 120))
    wrist = Image.fromarray(obs["observation.images.wrist"]).resize((120, 120))
    env.close()
    wr = Writer(out)
    T = 17.0
    for k in range(int(T * FPS)):
        t = k / FPS
        img = blank()
        d = ImageDraw.Draw(img)
        chip(img, "3 · What is a VLA?")
        d = ImageDraw.Draw(img)
        text(d, (W // 2, 112), "Vision-Language-Action (VLA) model", 40, FG, "bold", "mm")
        text(d, (W // 2, 160), "a vision-language model extended to output robot actions, "
             "end to end from cameras + instruction", 22, MUTED, "medium", "mm")
        a1, a2, a3, a4, a5 = (ease((t - s) / 0.7) for s in (1.0, 3.0, 5.0, 7.0, 9.5))
        # inputs
        if a1 > 0:
            img.paste(Image.blend(Image.new("RGB", front.size, BG), front, a1), (70, 230))
            img.paste(Image.blend(Image.new("RGB", wrist.size, BG), wrist, a1), (200, 230))
            c = lambda col: tuple(int(BG[i] + (col[i] - BG[i]) * a1) for i in range(3))  # noqa: E731
            text(d, (130, 366), "front", 17, c(MUTED), "medium", "mm")
            text(d, (260, 366), "wrist", 17, c(MUTED), "medium", "mm")
            text(d, (195, 412), "“pick the part and", 19, c(FG), "medium", "mm")
            text(d, (195, 438), "place it in the bin”", 19, c(FG), "medium", "mm")
            text(d, (195, 490), "joint state (7-D)", 19, c(FG), "medium", "mm")
        _arrow(d, (335, 370), (395, 370), a2)
        _box(d, (400, 260, 680, 480), "SmolVLM2", ["vision-language backbone", "image + text tokens",
                                                   "frozen during fine-tuning"], (98, 160, 230), a2)
        _arrow(d, (685, 370), (745, 370), a3)
        _box(d, (750, 260, 1000, 480), "Action expert", ["transformer, flow matching", "~100 M parameters",
                                                          "trained here"], ACCENT, a3)
        _arrow(d, (1005, 370), (1060, 370), a4)
        if a4 > 0:
            c = lambda col: tuple(int(BG[i] + (col[i] - BG[i]) * a4) for i in range(3))  # noqa: E731
            for j in range(8):
                y = 300 + j * 18
                d.rounded_rectangle((1070, y, 1210, y + 12), radius=4, fill=c((70 + 18 * j, 120, 90 + 10 * j)))
            text(d, (1140, 465), "action chunk", 19, c(FG), "demi", "mm")
            text(d, (1140, 492), "50 steps × 7 (2.5 s)", 17, c(MUTED), "medium", "mm")
        if a5 > 0:
            c = lambda col: tuple(int(BG[i] + (col[i] - BG[i]) * a5) for i in range(3))  # noqa: E731
            d.rounded_rectangle((120, 560, W - 120, 668), radius=16, fill=c((24, 30, 37)))
            text(d, (W // 2, 594), "Used here: SmolVLA (Hugging Face LeRobot 0.7.0)  ·  450 M parameters",
                 24, c(FG), "demi", "mm")
            text(d, (W // 2, 634), "base checkpoint lerobot/smolvla_base, pretrained on community robot "
                 "datasets  ·  fine-tuned on our demonstrations", 19, c(MUTED), "medium", "mm")
        wr.add(img)
    return wr.close()


# ---------------------------------------------------------------- 4 demonstrations
PHASES = ["approach", "descend", "grasp", "lift", "move to bin", "lower", "release", "retreat"]


def seg_demos(out):
    from expert import ScriptedExpert
    from tx60_env import TX60PickPlaceEnv
    env = TX60PickPlaceEnv()
    ex = ScriptedExpert(env, rng=np.random.default_rng(7))
    wr = Writer(out)

    def overlay(img, rec):
        chip(img, "4 · Demonstrations")
        inset(img, {"front": rec.obs["observation.images.front"], "wrist": rec.obs["observation.images.wrist"]},
              title="recorded at 20 Hz")
        i = int(np.searchsorted(ex.t_end, ex.t, side="right")) if hasattr(ex, "t_end") else 0
        dr = panel(img, (24, 84, 300, 84 + 36 + 34 * len(PHASES)), fill=(10, 14, 18, 200))
        text(dr, (44, 106), "expert phase", 18, MUTED, "demi", "lm")
        for j, ph in enumerate(PHASES):
            on = j == min(i, len(PHASES) - 1)
            y = 140 + 34 * j
            if on:
                dr.polygon([(44, y - 7), (44, y + 7), (56, y)], fill=ACCENT)
            text(dr, (66, y), ph, 21, ACCENT if on else FG, "demi" if on else "regular", "lm")
        caption(img, ["Scripted expert: damped-least-squares inverse kinematics on the true part pose",
                      "with noise on waypoints, timing and joints, so the demonstrations vary"])

    rec = Recorder(env, wr, lambda k: free_camera([0.45, 0.0, 0.28], 1.25, 150 + 0.25 * k / FPS * 10, -22), overlay)
    obs, _ = env.reset(seed=11)
    ex.reset()
    rec.start(obs)
    for _ in range(env.max_steps):
        obs, _, term, trunc, _ = env.step(ex.act(obs))
        if term or trunc:
            break
    rec.idle(0.8)
    # 2x2 montage of recorded dataset episodes (front | wrist), 1.5x speed
    vids = [imageio.mimread(ROOT / "outputs" / "sample_episodes" / f"episode_{i:03d}.mp4", memtest=False)
            for i in range(3)]
    vids.append(vids[0][::-1])  # 4th tile: reuse (reversed) only to fill the grid
    vids = vids[:3]
    tw, th = 600, 300
    n = int(6.5 * FPS)
    for k in range(n):
        img = blank()
        chip(img, "4 · Demonstrations")
        for j, v in enumerate(vids):
            f = v[min(int(k * 20 / FPS * 1.5), len(v) - 1)]
            x = 40 + (j % 2) * (tw + 40)
            y = 90 + (j // 2) * (th + 30)
            img.paste(Image.fromarray(f).resize((tw, th)), (x, y))
        d = ImageDraw.Draw(img)
        x, y = 40 + tw + 40, 90 + th + 30
        d.rounded_rectangle((x, y, x + tw, y + th), radius=14, fill=(24, 30, 37))
        stats = [("200", "episodes recorded"), ("27,400", "frames at 20 Hz"),
                 ("50 / 50", "expert success on test resets"), ("LeRobot", "dataset format (AV1 video), local")]
        for i, (big, small) in enumerate(stats):
            yy = y + 42 + i * 66
            text(d, (x + 30, yy), big, 30, ACCENT, "bold", "lm")
            text(d, (x + 200, yy), small, 21, FG, "medium", "lm")
        text(d, (40 + tw // 2, 90 + th + 30 + th + 26), "dataset samples: front | wrist (1.5× speed)", 18, MUTED,
             "medium", "mm")
        wr.add(img)
    env.close()
    return wr.close()


# ---------------------------------------------------------------- 5 training
def _loss_points():
    pts = {}
    for f, total, off in [("modal_train.log", 15000, 0), ("modal_resume.log", 5000, 10000)]:
        txt = (ROOT / "outputs" / f).read_text().replace("\r", "\n")
        for n, l in re.findall(rf" (\d+)/{total} \[[^\]]*\][^\n]*?\bloss:([0-9.]+)", txt):
            pts[int(n) + off] = float(l)
    s = sorted(pts)
    return np.array(s), np.array([pts[k] for k in s])


def seg_training(out):
    x, y = _loss_points()
    wr = Writer(out)
    gx0, gy0, gx1, gy1 = 110, 150, 760, 600
    ly = np.log10(y)
    lo, hi = np.log10(0.2), np.log10(3.0)
    px = gx0 + (x / 15000) * (gx1 - gx0)
    py = gy1 - (ly - lo) / (hi - lo) * (gy1 - gy0)
    T = 9.0
    for k in range(int(T * FPS)):
        t = k / FPS
        img = blank()
        chip(img, "5 · Fine-tuning")
        d = ImageDraw.Draw(img)
        for v in (0.3, 0.5, 1.0, 2.0):
            yy = gy1 - (np.log10(v) - lo) / (hi - lo) * (gy1 - gy0)
            d.line((gx0, yy, gx1, yy), fill=(40, 46, 52), width=1)
            text(d, (gx0 - 12, yy), f"{v:g}", 17, MUTED, "regular", "rm")
        for s in (0, 5000, 10000, 15000):
            xx = gx0 + s / 15000 * (gx1 - gx0)
            text(d, (xx, gy1 + 22), f"{s // 1000}k", 17, MUTED, "regular", "mm")
        text(d, ((gx0 + gx1) // 2, gy1 + 56), "training step", 19, MUTED, "medium", "mm")
        text(d, (gx0, gy0 - 30), "training loss (flow matching, log scale)", 20, MUTED, "medium", "lm")
        n = max(2, int(len(px) * ease(t / 6.0)))
        d.line(list(zip(px[:n], py[:n])), fill=ACCENT, width=3)
        d.ellipse((px[n - 1] - 6, py[n - 1] - 6, px[n - 1] + 6, py[n - 1] + 6), fill=ACCENT)
        text(d, (px[n - 1] + 12, py[n - 1] - 18), f"{y[n - 1]:.2f}", 20, FG, "demi", "lm")
        fx = 830
        facts = [("Cloud GPU", "Modal, NVIDIA A100 40 GB, bf16"), ("Recipe", "batch 32, 15,000 steps, lr 1e-4"),
                 ("Time", "~70 min of training"), ("Loss", f"{y[0]:.2f} at the start, {y[-1]:.2f} at the end"),
                 ("Trained", "action expert (~100 M params)")]
        for i, (a, b) in enumerate(facts):
            al = ease((t - 0.5 - 0.5 * i) / 0.5)
            c1 = tuple(int(BG[j] + (MUTED[j] - BG[j]) * al) for j in range(3))
            c2 = tuple(int(BG[j] + (FG[j] - BG[j]) * al) for j in range(3))
            text(d, (fx, 180 + 88 * i), a, 19, c1, "demi", "lm")
            text(d, (fx, 212 + 88 * i), b, 23, c2, "medium", "lm")
        wr.add(img)
    return wr.close()


# ---------------------------------------------------------------- 8 closing
def seg_closing(out, summary_rows=None):
    wr = Writer(out)
    T = 9.0
    rob = "brightness, part colour, part size and yaw changes"
    weak = ""
    if summary_rows:
        names = {"bin_shift": "bin moved", "distractors": "distractors", "cam_shift": "camera moved",
                 "light_side": "side light", "pos_ood": "larger offset"}
        worst = sorted(summary_rows, key=lambda r: r["success_rate"])[:3]
        weak = ", ".join(f"{names.get(r['condition'], r['condition'])} {100 * r['success_rate']:.0f}%" for r in worst)
    lines = [("CPU deployment", "100% success on 50 test episodes, ~0.93 s per action chunk"),
             ("Data and training", "200 scripted demonstrations, one ~70-minute A100 run"),
             ("Robust to", rob),
             ("Fails under", weak or "see robustness test"),
             ("Limits", "simulation only, one part type, privileged scripted demonstrations")]
    for k in range(int(T * FPS)):
        t = k / FPS
        img = blank()
        d = ImageDraw.Draw(img)
        text(d, (W // 2, 120), "Summary", 42, FG, "bold", "mm")
        for i, (a, b) in enumerate(lines):
            al = ease((t - 0.4 - 0.5 * i) / 0.5)
            c1 = tuple(int(BG[j] + (ACCENT[j] - BG[j]) * al) for j in range(3))
            c2 = tuple(int(BG[j] + (FG[j] - BG[j]) * al) for j in range(3))
            text(d, (170, 205 + 66 * i), a, 24, c1, "demi", "lm")
            text(d, (430, 205 + 66 * i), b, 24, c2, "medium", "lm")
        al = ease((t - 3.5) / 0.8)
        c = tuple(int(BG[j] + (FG[j] - BG[j]) * al) for j in range(3))
        cm = tuple(int(BG[j] + (MUTED[j] - BG[j]) * al) for j in range(3))
        d.line((200, 560, W - 200, 560), fill=tuple(int(BG[j] + (60 - BG[j]) * al) for j in range(3)), width=1)
        text(d, (W // 2, 610), AUTHOR, 34, c, "demi", "mm")
        text(d, (W // 2, 655), "MuJoCo  ·  Hugging Face LeRobot  ·  SmolVLA  ·  Modal", 20, cm, "medium", "mm")
        wr.add(img)
    return wr.close()


if __name__ == "__main__":
    import sys
    from vcommon import HERE
    seg = sys.argv[1:] or ["cover", "robot", "cell", "vla", "demos", "training"]
    for s in seg:
        n = globals()[f"seg_{s}"](HERE / "build" / f"{s}.mp4")
        print(f"{s}: {n} frames ({n / FPS:.1f} s)", flush=True)
