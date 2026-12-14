"""Figures for the Discover Robotics manuscript that are not already in ../paper/figures.

    cd smolvla_tx60/paper_discover && python make_figures_discover.py

multi_scene.pdf    three-object cell: front views of three layouts (one per instruction) and a wrist view
multi_results.pdf  per-object success and wrong-object rate of the three fine-tuning configurations
multi_loss.pdf     training loss of the three configurations versus passes over the data (epochs)
"""
import json
import re
import shutil
import sys
from math import sqrt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
INK, MUTED, GRID = "#1f1f1e", "#5f5f5c", "#d9d9d6"
# one colour per fine-tuning configuration (blue / orange / grey: distinguishable with colour-vision deficiency)
CONFIGS = [("eval_multi", "frozen, 300 demos", "#2f6aa3", "train_tx60_multi.log"),
           ("eval_multi900", "frozen, 900 demos", "#d7862b", "train_tx60_multi900.log"),
           ("eval_multi_unfrozen", "unfrozen, 300 demos", "#7a7a76", "train_tx60_multi_unfrozen.log")]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def fig_scene():
    from expert import ScriptedExpert
    from multi_env import OBJECTS, TX60MultiEnv
    env = TX60MultiEnv()
    views = []
    for seed, tgt in [(11, 0), (12, 1), (13, 2)]:
        obs, info = env.reset(seed=seed, target=tgt)
        views.append((obs["observation.images.front"], "target:\n" + OBJECTS[tgt]["name"]))
    ex = ScriptedExpert(env, rng=np.random.default_rng(0))            # wrist view at the end of the descent
    ex.reset()
    while ex.t < ex.t_end[1]:
        obs, *_ = env.step(ex.act(obs))
    wrist = obs["observation.images.wrist"]
    env.close()
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.95))
    labels = "abcd"
    for i, (ax, (img, t)) in enumerate(zip(axes, views + [(wrist, "wrist camera\nbefore the grasp in (c)")])):
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(f"({labels[i]}) {t}", fontsize=6.8, pad=2)
    fig.subplots_adjust(wspace=0.04)
    fig.savefig(FIG / "multi_scene.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG / "multi_scene.png", bbox_inches="tight", dpi=200)


def fig_results():
    from multi_env import OBJECTS
    summ = [json.loads((ROOT / "outputs" / c / "summary.json").read_text()) for c, *_ in CONFIGS]
    keys = [o["key"] for o in OBJECTS]
    groups = ["red cube", "green\ncylinder", "yellow\nhex prism", "all"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.28))
    w = 0.26
    x = np.arange(4)
    for j, (s, (_, lab, col, _)) in enumerate(zip(summ, CONFIGS)):
        k = [s["per_object"][kk]["success"] for kk in keys]
        n = [s["per_object"][kk]["episodes"] for kk in keys]
        k.append(sum(k)); n.append(sum(n))
        r = 100 * np.array(k) / np.array(n)
        lo, hi = zip(*[wilson(a, b) for a, b in zip(k, n)])
        xs = x + (j - 1) * w
        a1.bar(xs, r, w - 0.03, color=col, label=lab, zorder=2)
        a1.errorbar(xs, r, yerr=[r - 100 * np.array(lo), 100 * np.array(hi) - r], fmt="none", ecolor=INK,
                    elinewidth=0.6, capsize=1.3, zorder=3)
        for xi, kk, nn in zip(xs, k, n):
            a1.text(xi, 2, f"{kk}", ha="center", va="bottom", fontsize=5.6, color="white", zorder=4)
        # wrong-object rate (all objects)
        wk = sum(s["per_object"][kk]["wrong_object"] for kk in keys)
        wl, wh = wilson(wk, 60)
        a2.bar(j, 100 * wk / 60, 0.62, color=col, zorder=2)
        a2.errorbar(j, 100 * wk / 60, yerr=[[100 * (wk / 60 - wl)], [100 * (wh - wk / 60)]], fmt="none",
                    ecolor=INK, elinewidth=0.6, capsize=1.5, zorder=3)
        a2.text(j, 100 * wh + 1.5, f"{wk}/60", ha="center", fontsize=6.5, color=INK)
    a1.axhline(100, color=MUTED, lw=0.6, ls="--", zorder=1)
    a1.text(3.45, 102, "scripted expert: 60/60", ha="right", fontsize=6, color=MUTED)
    a1.set_xticks(x, groups)
    a1.set_ylim(0, 125)
    a1.set_yticks(range(0, 101, 20))
    a1.set_ylabel("success rate [%]")
    a1.set_title("(a) success by named object (20 episodes each; all: 60)", fontsize=7.5, loc="left")
    a1.legend(frameon=False, fontsize=6.5, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.0), handlelength=1.2,
              columnspacing=1.0)
    a2.set_xticks(range(3), [c[1].replace(", ", "\n") for c in CONFIGS])
    a2.set_ylim(0, 40)
    a2.set_ylabel("wrong object in bin [%]")
    a2.set_title("(b) wrong object placed (60 episodes)", fontsize=7.5, loc="left")
    for ax in (a1, a2):
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2, labelsize=6.8)
    fig.savefig(FIG / "multi_results.pdf", bbox_inches="tight")
    fig.savefig(FIG / "multi_results.png", bbox_inches="tight", dpi=200)


def read_loss(path: Path):
    """(epoch, loss) of the latest run in a LeRobot log that may hold earlier, restarted runs."""
    pat = re.compile(r"step:(\S+) smpl:\S+ ep:\S+ epch:([\d.]+) loss:([\d.]+)")
    pts = [(float(e), float(l)) for s, e, l in pat.findall(path.read_text(errors="ignore"))]
    start = max(i for i, (e, _) in enumerate(pts) if e < 0.15)        # last fresh start
    best = {}
    for e, l in pts[start:]:                                            # resumed segments overwrite overlaps
        best[round(e, 2)] = l
    e = np.array(sorted(best))
    return e, np.array([best[k] for k in e])


def fig_loss():
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    for _, lab, col, log in CONFIGS:
        e, l = read_loss(ROOT / "outputs" / "train_logs" / log)
        k = 9
        sm = np.convolve(l, np.ones(k) / k, mode="valid")
        ax.plot(e[k // 2:len(e) - k // 2], sm, color=col, lw=1.1, label=lab)
        ax.text(e[-1] + 0.2, sm[-1], f"{sm[-1]:.3f}", fontsize=6, color=col, va="center")
    ax.set_yscale("log")
    ax.set_ylim(0.18, 1.0)
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks([0.2, 0.3, 0.5, 1.0], ["0.2", "0.3", "0.5", "1.0"])
    ax.set_xlim(0, 18)
    ax.set_xlabel("passes over the training data (epochs)")
    ax.set_ylabel("training loss")
    ax.legend(frameon=False, fontsize=6.5)
    ax.grid(axis="y", color=GRID, lw=0.5, which="both")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2, labelsize=6.8)
    fig.savefig(FIG / "multi_loss.pdf", bbox_inches="tight")
    fig.savefig(FIG / "multi_loss.png", bbox_inches="tight", dpi=200)


if __name__ == "__main__":
    for f in ["cell", "loss", "robustness", "shifts"]:                 # figures of the single-object study
        shutil.copy(ROOT / "paper" / "figures" / f"{f}.pdf", FIG / f"{f}.pdf")
    fig_results()
    fig_loss()
    fig_scene()
    print("figures in", FIG)
