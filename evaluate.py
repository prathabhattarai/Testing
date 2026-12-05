"""CLI: evaluate a trained model on the test split and export metrics.

Example
-------
    python evaluate.py --model models/trained/best.pt --split test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import config
from src.database import record_experiment
from src.evaluation import EVALUATION_CONFIDENCE, evaluate_model, export_training_curves
from src.utils import get_logger

logger = get_logger(__name__)


def main() -> int:
    p = argparse.ArgumentParser(description="Evaluate RoadGuard AI model")
    p.add_argument("--model", default=str(config.BEST_MODEL_PATH))
    p.add_argument("--data", default=str(config.DATA_YAML_PATH))
    p.add_argument("--split", default="test")
    p.add_argument("--imgsz", type=int, default=config.DEFAULT_IMGSZ)
    p.add_argument("--conf", type=float, default=EVALUATION_CONFIDENCE,
                   help="Validation confidence threshold (keep low, e.g. 0.001, for full PR curves)")
    p.add_argument("--name", default="model_eval")
    p.add_argument("--results-csv", default=None, help="Ultralytics results.csv to export training curves from")
    p.add_argument("--record", action="store_true", help="Record experiment in SQLite")
    args = p.parse_args()

    out_dir = config.EVALUATIONS_DIR / args.name
    try:
        metrics = evaluate_model(
            model_path=args.model, data_yaml=args.data, split=args.split,
            imgsz=args.imgsz, confidence=args.conf, output_dir=out_dir,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1
    print("\n=== Evaluation metrics (real, from Ultralytics validation) ===")
    for k in ("precision", "recall", "f1_score", "mAP50", "mAP50_95", "inference_time_ms"):
        print(f"{k:>18}: {metrics.get(k)}")
    print("\nPer-class:")
    for c in metrics["per_class"]:
        print(f"  {c['class_name']:<22} P={c['precision']} R={c['recall']} mAP50={c['ap50']} mAP50-95={c['ap50_95']}")
    print("\nSaved to:", out_dir / "evaluation_metrics.json")

    if args.results_csv:
        curves = export_training_curves(args.results_csv, out_dir / "training_curves")
        print("Training curves:", curves)

    if args.record:
        record_experiment(
            name=args.name, model_type="YOLO11n", model_path=args.model, dataset=args.data,
            precision=metrics["precision"], recall=metrics["recall"], f1_score=metrics["f1_score"],
            map50=metrics["mAP50"], map50_95=metrics["mAP50_95"], inference_time_ms=metrics["inference_time_ms"],
            artifacts_dir=str(out_dir),
        )
        print("Recorded experiment in SQLite.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
