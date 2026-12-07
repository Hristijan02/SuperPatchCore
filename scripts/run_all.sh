#!/bin/bash
# All folds x the 5 paper seeds for one dataset, mode and backbone (skips runs that already have a result).
#   scripts/run_all.sh <dataset> <unsupervised|fully|weakly> [backbone=wideresnet50] [out=results/<dataset>_<mode>_<backbone>]
# Env: DATA_ROOT (default data), GPU (default 0), SEEDS (default "1337 42 134841 83783 414").
set -euo pipefail
cd "$(dirname "$0")/.."
DATASET="$1"; MODE="$2"
case "$MODE" in U) MODE=unsupervised ;; F) MODE=fully ;; W) MODE=weakly ;; esac
BACKBONE="${3:-wideresnet50}"; OUT="${4:-results/${DATASET}_${MODE}_${BACKBONE}}"
SEEDS=(${SEEDS:-1337 42 134841 83783 414})
FOLDS=$(python -c "from superpatchcore.configs import DATASETS; print(len(DATASETS['$DATASET']['splits']))")
mkdir -p "$OUT"
for ((fold = 0; fold < FOLDS; fold++)); do
  for seed in "${SEEDS[@]}"; do
    tag="${DATASET}_${MODE}_${BACKBONE}_fold${fold}_seed${seed}"
    [[ -f "$OUT/$tag.json" ]] && { echo "skip $tag"; continue; }
    CUDA_VISIBLE_DEVICES="${GPU:-0}" python run.py --dataset "$DATASET" --mode "$MODE" --backbone "$BACKBONE" \
      --fold "$fold" --seed "$seed" --data_root "${DATA_ROOT:-data}" --out "$OUT" 2>&1 | tee "$OUT/$tag.log"
  done
done
python scripts/aggregate.py "$OUT"
