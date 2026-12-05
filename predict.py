"""CLI: run actual YOLO11 inference on an image.

Example
-------
    python predict.py path/to/road.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import config
from src.detection import ModelNotAvailableError, RoadDamageDetector
from src.utils import get_logger

logger = get_logger(__name__)


def main() -> int:
    p = argparse.ArgumentParser(description="RoadGuard AI prediction")
    p.add_argument("image", help="Path to a JPG/JPEG/PNG road image")
    p.add_argument("--model", default=None, help="Model weights (default: trained best.pt, else COCO baseline)")
    p.add_argument("--conf", type=float, default=config.DEFAULT_CONFIDENCE)
    p.add_argument("--iou", type=float, default=config.DEFAULT_IOU)
    p.add_argument("--device", default=config.DEFAULT_DEVICE)
    p.add_argument("--out", default=str(config.ANNOTATED_IMAGES_DIR / "cli_annotated.png"), help="Annotated output path")
    args = p.parse_args()

    try:
        config.ensure_directories()
        if not Path(args.image).exists():
            raise FileNotFoundError(f"Image not found: {args.image}")
        detector = RoadDamageDetector(model_path=args.model, confidence=args.conf, iou=args.iou, device=args.device)
        print("Model:", detector.model_kind, "|", detector.model_path)
        if not detector.is_trained_road_damage_model:
            print(
                "WARNING: this is the COCO-pretrained baseline, not a road-damage model. "
                "Train models/trained/best.pt for meaningful results.",
                file=sys.stderr,
            )

        result = detector.predict_file(args.image, save_annotated_to=args.out)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except ModelNotAvailableError as exc:
        print(f"Model error: {exc}", file=sys.stderr)
        return 3
    except (ValueError, OSError) as exc:
        print(f"Could not process image: {exc}", file=sys.stderr)
        return 2

    print(f"\nImage: {args.image} ({result.image_width}x{result.image_height})")
    print(f"Inference time: {result.inference_time_ms:.1f} ms")
    print(f"Number of detections: {result.num_detections}")
    if result.num_detections == 0:
        print("No road damage detected at the current confidence threshold.")
    for d in result.detections:
        print(f"  - {d.class_name} (id={d.class_id}) conf={d.confidence:.3f} bbox={[round(v,1) for v in d.bbox]}")
    print("Annotated image saved to:", result.annotated_image_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
