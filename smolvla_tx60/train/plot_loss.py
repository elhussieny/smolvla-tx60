"""Plot the training loss from a lerobot-train log.

    python train/plot_loss.py outputs/train_smoke_cpu.log --log_freq 10
    python train/plot_loss.py ~/smolvla_tx60_runs/smolvla_tx60_gpu16.log --log_freq 400

LeRobot prints the step rounded ("step:1K", "step:2K", ...), so the x-axis is rebuilt from the
log-line index x --log_freq (micro-batches; divide by the grad-accumulation factor for updates).
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("log")
ap.add_argument("--log_freq", type=int, default=None, help="--log_freq used for training (default: guess)")
a = ap.parse_args()
log = Path(a.log)
txt = log.read_text().replace("\r", "\n")
rows = re.findall(r"\bstep:(\S+) .*?\bloss:([0-9.]+)", txt)
if not rows:
    raise SystemExit("no 'step:N ... loss:X' lines found")
freq = a.log_freq
if freq is None:  # first printed step is exact (< 1000) whenever log_freq < 1000
    first = rows[0][0]
    freq = int(first) if first.isdigit() else 100
loss = [float(l) for _, l in rows]
steps = [freq * (i + 1) for i in range(len(loss))]
fig, ax = plt.subplots(figsize=(6, 3), constrained_layout=True)
ax.plot(steps, loss, color="#1f1f1e", lw=1.6)
ax.set_xlabel("training step"); ax.set_ylabel("loss (flow matching)")
ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=.3)
out = log.with_suffix(".png")
fig.savefig(out, dpi=150)
print(f"{len(loss)} points (every {freq} steps), first {loss[0]:.3f} -> last {loss[-1]:.3f}; wrote {out}")
