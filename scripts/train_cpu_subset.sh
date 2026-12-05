#!/usr/bin/env bash
# Train and evaluate YOLO11n on the prepared subset (CPU-friendly defaults).
# Override any value with environment variables, e.g.:
#   EPOCHS=30 IMGSZ=416 BATCH=16 scripts/train_cpu_subset.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

EPOCHS="${EPOCHS:-30}"
IMGSZ="${IMGSZ:-416}"
BATCH="${BATCH:-16}"
WORKERS="${WORKERS:-2}"
DEVICE="${DEVICE:-cpu}"
NAME="${NAME:-roadguard_india_2000}"
DATA="${DATA:-data/splits/data.yaml}"
PYTHON="$ROOT/.venv/bin/python"
[[ -x "$PYTHON" ]] || PYTHON="python3"

if [[ ! -f "$DATA" ]]; then
  echo "data.yaml not found: $DATA" >&2
  echo "Run scripts/prepare_cpu_subset.sh first." >&2
  exit 1
fi

echo "Training: epochs=$EPOCHS imgsz=$IMGSZ batch=$BATCH device=$DEVICE name=$NAME"
"$PYTHON" train.py --data "$DATA" --epochs "$EPOCHS" --imgsz "$IMGSZ" \
  --batch "$BATCH" --workers "$WORKERS" --device "$DEVICE" --name "$NAME"

RESULTS_CSV="models/trained/runs/${NAME}/results.csv"
echo "Evaluating best.pt on the held-out test split ..."
"$PYTHON" evaluate.py --model models/trained/best.pt --data "$DATA" --split test \
  --imgsz "$IMGSZ" --name model_eval --record --results-csv "$RESULTS_CSV"

echo "Done. Model: models/trained/best.pt"
echo "Metrics: outputs/evaluations/model_eval/evaluation_metrics.json"
