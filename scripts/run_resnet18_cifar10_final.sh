#!/usr/bin/env bash
set -euo pipefail

# Focused final CNN experiment: SR-Adam vs AdamW and AMSGrad on CIFAR-10.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python}"
STAMP="$(date +%Y%m%d_%H%M%S)"
mkdir -p results logs

# Pause only between complete training trials; set to 0 to disable.
export GPU_COOLDOWN_SECONDS="${GPU_COOLDOWN_SECONDS:-180}"

OUT="${OUT:-results/resnet18_cifar10_final_${STAMP}.csv}"
LOG="${LOG:-logs/resnet18_cifar10_final_${STAMP}.log}"
RESUME="${RESUME:-0}"

echo "Repository: $ROOT"
echo "Python: $("$PYTHON" --version 2>&1)"
echo "Optimizers: adamw amsgrad sradam"
echo "Output CSV: $OUT"
echo "Log: $LOG"
echo "Cooldown between completed trials: ${GPU_COOLDOWN_SECONDS} sec"

"$PYTHON" -m py_compile code/train_optimizer_comparison.py code/sr_adam.py
"$PYTHON" code/test_optimizer_comparison.py
"$PYTHON" code/test_adaptive_memory.py

RESUME_ARGS=()
if [[ "$RESUME" == "1" ]]; then
  if [[ ! -s "$OUT" ]]; then
    echo "Resume requested, but OUT does not point to a non-empty CSV: $OUT" >&2
    exit 2
  fi
  RESUME_ARGS=(--resume)
elif [[ -e "$OUT" ]]; then
  echo "Output already exists. Set RESUME=1 to continue it, or choose a new OUT path." >&2
  exit 2
fi

"$PYTHON" code/train_optimizer_comparison.py \
  --architecture resnet18_cifar \
  --scheduler cosine \
  --datasets cifar10 \
  --optimizers adamw amsgrad sradam \
  --lr-grid 0.0003 0.001 \
  --weight-decay-grid 0 0.01 \
  --tune-seeds 2 \
  --tune-epochs 100 \
  --seeds 5 \
  --epochs 100 \
  --batch-size 128 \
  --eval-batch-size 512 \
  --workers 4 \
  "${RESUME_ARGS[@]}" \
  --out "$OUT" 2>&1 | tee "$LOG"

echo "Completed."
echo "Results: $OUT"
echo "Metadata: ${OUT%.csv}_meta.json"
