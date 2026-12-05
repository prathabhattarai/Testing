#!/usr/bin/env python3
"""Verify a prepared YOLO dataset: leakage, labels, images, class balance.

Usage
-----
    python scripts/verify_dataset.py --data data/splits_india_2000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src.utils import write_json  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> int:
    p = argparse.ArgumentParser(description="Verify YOLO dataset integrity")
    p.add_argument("--data", default=str(config.DATA_SPLITS_DIR), help="Dataset root with data.yaml")
    p.add_argument("--out", default=str(config.OUTPUTS_DIR / "dataset_stats" / "verification.json"))
    args = p.parse_args()
    root = Path(args.data)
    yaml_path = root / "data.yaml"

    report: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(root),
        "data_yaml": str(yaml_path),
        "data_yaml_exists": yaml_path.exists(),
        "splits": {},
        "overlaps": {},
        "class_distribution": {},
        "errors": [],
    }
    if not yaml_path.exists():
        report["errors"].append(f"missing {yaml_path}")
        write_json(Path(args.out), report)
        print(json.dumps(report, indent=2))
        return 1

    stems: dict[str, set[str]] = defaultdict(set)
    dist: Counter = Counter()
    total_images = total_boxes = 0
    manifest = hashlib.sha256()

    for split in ("train", "val", "test"):
        images_dir = root / split / "images"
        labels_dir = root / split / "labels"
        images = [p for p in images_dir.glob("*") if p.suffix.lower() in IMAGE_EXTS] if images_dir.exists() else []
        labels = list(labels_dir.glob("*.txt")) if labels_dir.exists() else []
        image_stems = {p.stem for p in images}
        label_stems = {p.stem for p in labels}
        stems[split] = image_stems

        info = {
            "images": len(images),
            "labels": len(labels),
            "missing_labels": sorted(image_stems - label_stems)[:20],
            "orphan_labels": sorted(label_stems - image_stems)[:20],
            "empty_labels": 0,
            "malformed_rows": 0,
            "out_of_range_rows": 0,
            "boxes": 0,
            "image_load_failures": [],
        }
        for img in sorted(images):
            try:
                with Image.open(img) as im:
                    im.verify()
            except Exception as exc:  # noqa: BLE001
                info["image_load_failures"].append(f"{img.name}: {exc}")
            manifest.update(f"{split}/images/{img.name}\n".encode())
        for lbl in sorted(labels):
            rows = [line for line in lbl.read_text(encoding="utf-8").splitlines() if line.strip()]
            if not rows:
                info["empty_labels"] += 1
            for line in rows:
                info["boxes"] += 1
                total_boxes += 1
                parts = line.split()
                if len(parts) != 5:
                    info["malformed_rows"] += 1
                    continue
                try:
                    cid = int(parts[0])
                    vals = [float(v) for v in parts[1:]]
                except ValueError:
                    info["malformed_rows"] += 1
                    continue
                if cid not in range(len(config.DAMAGE_CLASSES)) or any(not (0.0 <= v <= 1.0) for v in vals):
                    info["out_of_range_rows"] += 1
                else:
                    dist[f"{cid}:{config.DAMAGE_CLASSES[cid]}"] += 1
            manifest.update(f"{split}/labels/{lbl.name}\n{lbl.read_text(encoding='utf-8')}\n".encode())

        total_images += len(images)
        report["splits"][split] = info

    overlaps = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlaps[f"{a}_vs_{b}"] = len(stems[a] & stems[b])
    report["overlaps"] = overlaps
    report["total_images"] = total_images
    report["total_boxes"] = total_boxes
    report["class_distribution"] = dict(sorted(dist.items()))
    report["manifest_sha256"] = manifest.hexdigest()
    report["ok"] = (
        not report["errors"]
        and all(v == 0 for v in overlaps.values())
        and all(
            s["missing_labels"] == [] and s["orphan_labels"] == [] and s["malformed_rows"] == 0
            and s["out_of_range_rows"] == 0 and s["image_load_failures"] == []
            for s in report["splits"].values()
        )
    )

    write_json(Path(args.out), report)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
