"""CLI: train a YOLO11 road-damage model.

Example
-------
    python train.py --data data/splits/data.yaml --epochs 100 --imgsz 640 --batch 16 --lr 0.01
"""

from __future__ import annotations

import argparse
from pathlib import Path

import config
from src.training import TrainingConfig, train_model
from src.evaluation import export_training_curves
from src.utils import get_logger

logger = get_logger(__name__)


def main() -> int:
    p = argparse.ArgumentParser(description="Train RoadGuard AI YOLO11 model")
    p.add_argument("--data", default=str(config.DATA_YAML_PATH), help="Path to data.yaml")
    p.add_argument("--base-model", default=config.YOLO_BASE_MODEL, help="Pretrained starting weights")
    p.add_argument("--epochs", type=int, default=config.DEFAULT_EPOCHS)
    p.add_argument("--imgsz", type=int, default=config.DEFAULT_IMGSZ)
    p.add_argument("--batch", type=int, default=config.DEFAULT_BATCH_SIZE)
    p.add_argument("--lr", type=float, default=config.DEFAULT_LEARNING_RATE, help="Initial learning rate (lr0)")
    p.add_argument("--device", default=config.DEFAULT_DEVICE, help="'auto', 'cpu', '0', 'mps'...")
    p.add_argument("--workers", type=int, default=config.DEFAULT_WORKERS)
    p.add_argument("--name", default="roadguard_yolo11n")
    p.add_argument("--no-augment", action="store_true", help="Disable augmentation")
    args = p.parse_args()

    cfg = TrainingConfig(
        data_yaml=Path(args.data),
        base_model=args.base_model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch_size=args.batch,
        learning_rate=args.lr,
        device=args.device,
        workers=args.workers,
        name=args.name,
        augment=not args.no_augment,
    )
    summary = train_model(cfg)
    logger.info("Training summary: %s", summary)

    if summary.get("results_csv"):
        curves = export_training_curves(summary["results_csv"], config.EVALUATIONS_DIR / "training_curves")
        logger.info("Training curves: %s", curves)

    print("\nBest model:", summary.get("best_model"))
    print("Results CSV:", summary.get("results_csv"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
