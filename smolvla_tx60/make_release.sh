#!/usr/bin/env bash
# Stage a public release of the code (no datasets, checkpoints or the manuscript) in $OUT.
#   bash make_release.sh [OUT]          default OUT=~/smolvla_tx60_release
# Layout keeps the relative include of the arm model (assets/scene_pick_place.xml -> ../../mujoco/...).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$HOME/smolvla_tx60_release}"
rm -rf "$OUT"
mkdir -p "$OUT/smolvla_tx60" "$OUT/mujoco"
cp -R "$HERE/../mujoco/staubli_tx60" "$OUT/mujoco/"
cd "$HERE"
for f in *.py *.sh requirements.txt README.md train_colab.ipynb .gitignore; do
  [ -e "$f" ] && cp "$f" "$OUT/smolvla_tx60/"
done
cp -R assets train tests "$OUT/smolvla_tx60/"
mkdir -p "$OUT/smolvla_tx60/video" && cp video/*.py "$OUT/smolvla_tx60/video/"
# evaluation results (json only) so that every number in the paper can be recomputed
mkdir -p "$OUT/smolvla_tx60/outputs"
for d in eval_modal15k eval_multi eval_multi900 eval_multi_unfrozen robustness revision; do
  [ -d "outputs/$d" ] && rsync -a --include='*/' --include='*.json' --include='*.md' --exclude='*' "outputs/$d" "$OUT/smolvla_tx60/outputs/"
done
cp paper_discover/make_figures_discover.py paper_discover/make_figures_revision.py "$OUT/smolvla_tx60/outputs/" 2>/dev/null || true
find "$OUT" -name '__pycache__' -prune -exec rm -rf {} + ; find "$OUT" -name '.DS_Store' -delete
find "$OUT" -name "*.json" -exec sed -i "" -E "s|/Users/[^/\"]+/|~/|g" {} +
cat > "$OUT/README.md" <<'EOF'
# SmolVLA on a simulated Stäubli TX60: CPU deployment benchmark

Code accompanying "Fine tuning a small vision language action model for industrial pick and place on a
laptop CPU with a simulated Stäubli TX60 robot" (Discover Robotics). See `smolvla_tx60/README.md` for
setup, recording, training, evaluation, and the revision experiments (`deploy_eval.py`, `modal_eval.py`,
`heldout_loss.py`). The arm model in `mujoco/staubli_tx60` is generated from the ROS-Industrial
`staubli_tx60_support` package (Apache-2.0).

Datasets and fine-tuned checkpoints: see the DOI in the paper's data availability statement. The
datasets can also be regenerated exactly from the seeds with `record_dataset.py` / `record_multi.py`.
EOF
du -sh "$OUT"; echo "staged in $OUT"
