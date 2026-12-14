"""Shared helpers for the demo video: fonts, overlays, 720p MuJoCo recording, video writing."""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

W, H, FPS = 1280, 720, 30
BG = (15, 20, 25)
FG = (236, 238, 240)
MUTED = (154, 164, 174)
ACCENT = (245, 179, 1)
GOOD = (63, 185, 80)
BAD = (248, 81, 73)
PANEL = (15, 20, 25, 200)
AVENIR = "/System/Library/Fonts/Avenir Next.ttc"
_FACE = {"bold": 0, "demi": 2, "medium": 5, "regular": 7}


@lru_cache(maxsize=None)
def font(size: int, face: str = "regular") -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(AVENIR, size, index=_FACE[face])


def blank(color=BG) -> Image.Image:
    return Image.new("RGB", (W, H), color)


def text(d: ImageDraw.ImageDraw, xy, s, size=28, color=FG, face="regular", anchor="la"):
    d.text(xy, s, font=font(size, face), fill=color, anchor=anchor)


def panel(img: Image.Image, box, fill=PANEL, radius=14) -> ImageDraw.ImageDraw:
    """Semi-transparent rounded panel; returns a Draw on the composited image (img is modified)."""
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(ov).rounded_rectangle(box, radius=radius, fill=fill)
    img.paste(Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB"))
    return ImageDraw.Draw(img)


def chip(img: Image.Image, label: str):
    """Section label, top-left."""
    f = font(22, "demi")
    w = int(f.getlength(label)) + 36
    d = panel(img, (24, 22, 24 + w, 62), fill=(15, 20, 25, 215), radius=20)
    d.ellipse((38, 37, 48, 47), fill=ACCENT)
    text(d, (58, 42), label, 22, FG, "demi", "lm")


def caption(img: Image.Image, lines, y_bottom=H - 28):
    """Bottom caption (1-2 lines)."""
    lines = [lines] if isinstance(lines, str) else lines
    f = font(26, "medium")
    w = max(int(f.getlength(s)) for s in lines) + 48
    h = 38 * len(lines) + 20
    x0 = (W - w) // 2
    d = panel(img, (x0, y_bottom - h, x0 + w, y_bottom), fill=(10, 14, 18, 205))
    for i, s in enumerate(lines):
        text(d, (W // 2, y_bottom - h + 29 + 38 * i), s, 26, FG, "medium", "mm")


def inset(img: Image.Image, frames: dict, x0=W - 24, y0=86, size=176, title="model input"):
    """Model-input camera thumbnails stacked at the top-right."""
    keys = list(frames)
    h = 30 + len(keys) * (size + 34)
    d = panel(img, (x0 - size - 20, y0, x0, y0 + h), fill=(10, 14, 18, 200))
    text(d, (x0 - size // 2 - 10, y0 + 18), title, 18, MUTED, "demi", "mm")
    for i, k in enumerate(keys):
        y = y0 + 34 + i * (size + 34)
        img.paste(Image.fromarray(frames[k]).resize((size, size), Image.BILINEAR), (x0 - size - 10, y))
        text(d, (x0 - size // 2 - 10, y + size + 14), k, 17, FG, "medium", "mm")


def badge(img: Image.Image, ok: bool, xy=(W - 24, H - 24), size=26, anchor_right=True):
    s = "SUCCESS" if ok else "FAILURE"
    f = font(size, "bold")
    w, h = int(f.getlength(s)) + 30, size + 18
    x1, y1 = xy
    x0, y0 = (x1 - w, y1 - h) if anchor_right else (x1, y1 - h)
    d = panel(img, (x0, y0, x0 + w, y0 + h), fill=(*(GOOD if ok else BAD), 235), radius=10)
    text(d, (x0 + w // 2, y0 + h // 2), s, size, (255, 255, 255), "bold", "mm")


def free_camera(lookat, distance, azimuth, elevation) -> mujoco.MjvCamera:
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = lookat
    c.distance, c.azimuth, c.elevation = distance, azimuth, elevation
    return c


def hi_res_renderer(model: mujoco.MjModel, w=W, h=H) -> mujoco.Renderer:
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, w)
    model.vis.global_.offheight = max(model.vis.global_.offheight, h)
    model.vis.quality.shadowsize = 8192
    return mujoco.Renderer(model, h, w)


class Writer:
    def __init__(self, path: Path, fps=FPS):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.w = imageio.get_writer(path, fps=fps, codec="libx264", quality=9, macro_block_size=1,
                                    pixelformat="yuv420p", ffmpeg_log_level="error")
        self.n = 0

    def add(self, frame):
        self.w.append_data(np.asarray(frame))
        self.n += 1

    def hold(self, frame, seconds):
        for _ in range(int(round(seconds * FPS))):
            self.add(frame)

    def close(self):
        self.w.close()
        return self.n


class Recorder:
    """Patches env.step so a free camera is rendered at FPS in simulated time (between physics
    substeps), with an overlay callback. Frames go straight to a Writer."""

    def __init__(self, env, writer: Writer, cam_fn, overlay_fn=None, size=(W, H)):
        self.env, self.wr, self.cam_fn, self.overlay_fn = env, writer, cam_fn, overlay_fn
        self.size = size
        self.r = hi_res_renderer(env.model, *size)
        self.next_t = None
        self.k = 0
        self.obs = None
        self.state = {}
        env.step = self._step  # instance attribute shadows the method

    def start(self, obs):
        self.obs = obs
        self.next_t = self.env.data.time

    def capture(self):
        d = self.env.data
        while self.next_t is not None and d.time + 1e-9 >= self.next_t:
            self.r.update_scene(d, camera=self.cam_fn(self.k))
            img = Image.fromarray(self.r.render())
            if self.overlay_fn is not None:
                self.overlay_fn(img, self)
            self.wr.add(img)
            self.k += 1
            self.next_t += 1.0 / FPS

    def _step(self, action):
        e = self.env
        e.cmd = e.rate_limit(e.clip_action(action))
        e._apply_ctrl(e.cmd)
        for _ in range(e.substeps):
            mujoco.mj_step(e.model, e.data)
            self.capture()
        e.steps += 1
        ok = e.is_success()
        self.obs = e.get_obs()
        return self.obs, float(ok), ok, e.steps >= e.max_steps, {"is_success": ok}

    def idle(self, seconds):
        """Keep simulating with the last command (e.g. to show the result after success)."""
        e = self.env
        for _ in range(int(seconds / e.model.opt.timestep)):
            mujoco.mj_step(e.model, e.data)
            self.capture()
