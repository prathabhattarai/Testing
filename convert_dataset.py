"""CLI: convert an RDD2022 raw tree (Pascal VOC XML) into a YOLO dataset.

Example
-------
    python convert_dataset.py --raw data/raw/RDD2022 --out data/splits
"""

from __future__ import annotations

import argparse

import config
from src.dataset_converter import build_yolo_dataset, generate_statistics, visualize_dataset
from src.utils import get_logger

logger = get_logger(__name__)


def main() -> int:
    p = argparse.ArgumentParser(description="RDD2022 -> YOLO11 dataset converter")
    p.add_argument("--raw", required=True, help="Raw RDD2022 root (contains per-country train/test dirs)")
    p.add_argument("--out", default=str(config.DATA_SPLITS_DIR), help="Output YOLO dataset root")
    p.add_argument("--train-ratio", type=float, default=config.TRAIN_RATIO)
    p.add_argument("--val-ratio", type=float, default=config.VAL_RATIO)
    p.add_argument("--test-ratio", type=float, default=config.TEST_RATIO)
    p.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    p.add_argument("--augment-train", action="store_true", help="Write extra augmented copies for the train split")
    p.add_argument(
        "--max-images", type=int, default=None,
        help="Optional cap on images (rare-class-aware stratified subset, useful for CPU training).",
    )
    args = p.parse_args()

    stats = build_yolo_dataset(
        raw_root=args.raw, out_root=args.out,
        train_ratio=args.train_ratio, val_ratio=args.val_ratio, test_ratio=args.test_ratio,
        seed=args.seed, augment_train=args.augment_train, max_images=args.max_images,
    )
    logger.info("Stats: %s", stats)
    print("\nClass distribution:", stats["class_distribution_total"])
    print("Splits:", stats["splits"])
    print("data.yaml:", stats["data_yaml"])

    table = generate_statistics(args.out)
    print("\nPer-split counts:\n", table.to_string(index=False))
    saved = visualize_dataset(args.out)
    print("Visualisations saved to:", saved)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
