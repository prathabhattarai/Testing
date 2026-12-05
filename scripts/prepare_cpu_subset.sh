#!/usr/bin/env bash
# Extract ONE country from the downloaded RDD2022 outer archive and build a
# CPU-friendly YOLO subset. The outer archive stores each country as a nested
# zip (RDD2022/<Country>.zip), so we stream just that member out first.
#
# Usage:
#   scripts/prepare_cpu_subset.sh [Country] [max_images]
#   scripts/prepare_cpu_subset.sh India 2000
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
COUNTRY="${1:-India}"
MAX_IMAGES="${2:-2000}"

OUTER="$ROOT/data/raw/RDD2022_released_through_CRDDC2022.zip"
INNER="$ROOT/data/raw/${COUNTRY}.zip"
RAW="$ROOT/data/raw/RDD2022"
PYTHON="$ROOT/.venv/bin/python"
[[ -x "$PYTHON" ]] || PYTHON="python3"

if [[ ! -f "$OUTER" ]]; then
  echo "Outer archive not found: $OUTER" >&2
  echo "Run scripts/download_dataset.sh first." >&2
  exit 1
fi

# Refuse to use a partially-downloaded archive (no central directory).
if ! unzip -l "$OUTER" >/dev/null 2>&1; then
  echo "Archive is incomplete/corrupt (no central directory). Finish the download first." >&2
  exit 1
fi

echo "[1/3] Extracting nested archive RDD2022/${COUNTRY}.zip ..."
unzip -p "$OUTER" "RDD2022/${COUNTRY}.zip" > "$INNER"

echo "[2/3] Verifying and extracting ${COUNTRY} images/annotations ..."
unzip -t "$INNER" >/dev/null
mkdir -p "$RAW"
unzip -o -q "$INNER" -d "$RAW"      # creates $RAW/$COUNTRY/{train,test}
rm -f "$INNER"

echo "[3/3] Converting to YOLO (max_images=${MAX_IMAGES}) ..."
cd "$ROOT"
"$PYTHON" convert_dataset.py --raw "$RAW" --out data/splits --max-images "$MAX_IMAGES"
"$PYTHON" scripts/verify_dataset.py --data data/splits

echo "Done. Next: scripts/train_cpu_subset.sh"
