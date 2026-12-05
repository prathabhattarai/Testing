#!/usr/bin/env bash
# Download genuine RDD2022 (Figshare) and extract. Large data stays out of GitHub.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$ROOT/data/raw"
URL="https://ndownloader.figshare.com/files/38030910"
ZIP="$ROOT/data/raw/RDD2022_released_through_CRDDC2022.zip"
echo "Downloading RDD2022 -> $ZIP"
curl -L -C - "$URL" -o "$ZIP"
echo "Extracting -> $ROOT/data/raw/RDD2022"
mkdir -p "$ROOT/data/raw/RDD2022"
unzip -o "$ZIP" -d "$ROOT/data/raw/RDD2022"
echo "Done. Next: python convert_dataset.py --raw data/raw/RDD2022 --out data/splits"
