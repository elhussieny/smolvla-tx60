#!/usr/bin/env bash
# CPU smoke test: ~200 SmolVLA fine-tuning steps on the local dataset, only to prove the pipeline runs.
# Usage: bash train/train_smoke_cpu.sh            (from smolvla_tx60/, conda env "smolvla" active)
set -euo pipefail
cd "$(dirname "$0")/.."
RUNS="${SMOLVLA_RUNS:-$HOME/smolvla_tx60_runs}"   # checkpoints are ~2 GB: keep them out of iCloud
OUT="$RUNS/smoke_cpu"
rm -rf "$OUT"
# lerobot_train_fp32.py = lerobot-train with the policy cast to float32 (bf16 is ~25x slower on CPU)
python train/lerobot_train_fp32.py \
  --policy.path=lerobot/smolvla_base \
  --policy.device=cpu \
  --policy.push_to_hub=false \
  --dataset.repo_id=local/tx60_pick_place \
  --dataset.root=data/tx60_pick_place \
  --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --batch_size=4 \
  --steps=200 \
  --num_workers=2 \
  --log_freq=10 \
  --save_freq=200 \
  --trackio.enable=false \
  --output_dir="$OUT" \
  --job_name=smolvla_tx60_smoke_cpu \
  "$@"
