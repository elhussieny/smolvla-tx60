#!/usr/bin/env bash
# Fine-tune lerobot/smolvla_base on the TX60 pick-and-place dataset on a local NVIDIA GPU.
# Usage: bash train/train_gpu.sh [extra lerobot-train flags]
# Defaults for a small dataset (200 episodes, ~27k frames): batch 32, 15k steps, lr 1e-4 with
# 1k warm-up and cosine decay over the run; vision encoder frozen, action expert trained (SmolVLA
# fine-tuning defaults). Loss is printed every 100 steps; add --wandb.enable=true or
# --trackio.enable=true for curves. Not timed here (SmolVLA docs: ~4 h for 20k steps, batch 64, A100).
set -euo pipefail
cd "$(dirname "$0")/.."
RUNS="${SMOLVLA_RUNS:-$HOME/smolvla_tx60_runs}"
OUT="$RUNS/smolvla_tx60_gpu"
lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --dataset.repo_id=local/tx60_pick_place \
  --dataset.root=data/tx60_pick_place \
  --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --batch_size=32 \
  --steps=15000 \
  --policy.scheduler_warmup_steps=1000 \
  --policy.scheduler_decay_steps=15000 \
  --num_workers=8 \
  --log_freq=100 \
  --save_freq=5000 \
  --trackio.enable=false \
  --output_dir="$OUT" \
  --job_name=smolvla_tx60 \
  "$@"
