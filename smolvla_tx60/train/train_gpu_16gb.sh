#!/usr/bin/env bash
# Fine-tune lerobot/smolvla_base on a 16 GB NVIDIA GPU (e.g. Quadro RTX 5000, RTX 5000 Ada Laptop,
# RTX 4080/5080, T4).
# Usage: bash train/train_gpu_16gb.sh [extra lerobot-train flags]
#
# Same recipe as train_gpu.sh (effective batch 32, 15k optimizer updates), but batch 8 x 4 gradient-accumulation
# steps so activations fit in 16 GB. Runs through lerobot_train_fp32.py, which keeps the bf16 VLM on
# Ampere-or-newer GPUs and casts the policy to float32 on pre-Ampere GPUs (Turing has no bf16).
# If you hit CUDA OOM: BATCH=4 ACCUM=8 bash train/train_gpu_16gb.sh
# Shorter run: UPDATES=8000 bash train/train_gpu_16gb.sh
# If you have spare memory (check nvidia-smi): BATCH=16 ACCUM=2 bash train/train_gpu_16gb.sh
set -euo pipefail
cd "$(dirname "$0")/.."
RUNS="${SMOLVLA_RUNS:-$HOME/smolvla_tx60_runs}"
OUT="$RUNS/smolvla_tx60_gpu16"
BATCH="${BATCH:-8}"
ACCUM="${ACCUM:-4}"
UPDATES="${UPDATES:-15000}"             # optimizer updates (same as train_gpu.sh)
# LeRobot 0.7.0 counts --steps, the LR schedule, log_freq and save_freq in micro-batches, so scale by ACCUM.
STEPS=$((UPDATES * ACCUM))
mkdir -p "$RUNS"
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU visible'; \
p=torch.cuda.get_device_properties(0); print(f'GPU: {p.name}, {p.total_memory/2**30:.1f} GB, sm_{p.major}{p.minor}', \
'(bf16)' if p.major>=8 else '(no bf16 -> float32)')"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python train/lerobot_train_fp32.py \
  --policy.path=lerobot/smolvla_base \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --dataset.repo_id=local/tx60_pick_place \
  --dataset.root=data/tx60_pick_place \
  --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --batch_size="$BATCH" \
  --accelerator.gradient_accumulation.steps="$ACCUM" \
  --steps="$STEPS" \
  --policy.scheduler_warmup_steps=$((1000 * ACCUM)) \
  --policy.scheduler_decay_steps="$STEPS" \
  --num_workers=6 \
  --log_freq=$((100 * ACCUM)) \
  --save_freq=$((5000 * ACCUM)) \
  --trackio.enable=false \
  --output_dir="$OUT" \
  --job_name=smolvla_tx60_gpu16 \
  "$@" 2>&1 | tee "$RUNS/smolvla_tx60_gpu16.log"
