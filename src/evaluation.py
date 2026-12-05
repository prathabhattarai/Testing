"""Model evaluation.

Computes precision, recall, mAP@0.50, mAP@0.50:0.95, F1, per-class metrics,
confusion matrix, inference time, and exports training/validation loss curves.
Never invents scores: metrics come from running Ultralytics validation on a
real dataset split. Missing values are reported as ``None``.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

import config
from src.utils import get_logger, read_json, write_json

logger = get_logger(__name__)


def _num(v):
    try:
        f = float(v)
        return None if np.isnan(f) else f
    except (TypeError, ValueError):
        return None


# Validation must keep low-confidence predictions so the full precision-recall
# curve is available to Ultralytics. 0.25 is a *detection* threshold and would
# silently deflate recall / mAP if reused for evaluation.
EVALUATION_CONFIDENCE: float = 0.001


def evaluate_model(
    model_path: str | Path | None = None,
    data_yaml: str | Path | None = None,
    split: str = "test",
    imgsz: int = config.DEFAULT_IMGSZ,
    confidence: float = EVALUATION_CONFIDENCE,
    iou: float = config.DEFAULT_IOU,
    device: str | None = None,
    output_dir: str | Path | None = None,
) -> dict:
    """Run Ultralytics validation and extract real metrics.

    Returns a metrics dict; also writes ``evaluation_metrics.json`` +
    confusion matrix + curves into ``output_dir``.
    """
    from ultralytics import YOLO

    from src.training import select_device

    model_path = str(model_path or config.BEST_MODEL_PATH)
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    data_yaml = str(data_yaml or config.DATA_YAML_PATH)
    if not Path(data_yaml).exists():
        raise FileNotFoundError(f"data.yaml not found: {data_yaml}")

    out_dir = Path(output_dir or (config.EVALUATIONS_DIR / "model_eval"))
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or select_device(config.DEFAULT_DEVICE)

    model = YOLO(model_path)

    start = time.perf_counter()
    metrics = model.val(
        data=data_yaml,
        split=split,
        imgsz=imgsz,
        conf=confidence,
        iou=iou,
        device=dev,
        project=str(out_dir),
        name="ultralytics_val",
        exist_ok=True,
        verbose=False,
        plots=True,  # confusion matrix + PR curves saved by Ultralytics
    )
    eval_seconds = time.perf_counter() - start

    # Ultralytics metrics object
    box = getattr(metrics, "box", None)
    names = getattr(metrics, "names", None) or config.CLASS_ID_TO_NAME
    nc = len(config.DAMAGE_CLASSES)

    precision = _num(getattr(box, "mp", None)) if box else None        # mean precision
    recall = _num(getattr(box, "mr", None)) if box else None           # mean recall
    map50 = _num(getattr(box, "map50", None)) if box else None
    map5095 = _num(getattr(box, "map", None)) if box else None

    f1 = None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)

    # Per-class arrays (guard against NumPy truth-value ambiguity)
    def _as_list(value):
        return [] if value is None else list(value)

    p_arr = _as_list(getattr(box, "p", None))
    r_arr = _as_list(getattr(box, "r", None))
    ap50_arr = _as_list(getattr(box, "ap50", None))
    ap_arr = _as_list(getattr(box, "ap", None))

    per_class: list[dict] = []
    for i in range(nc):
        name = names.get(i, config.CLASS_ID_TO_NAME.get(i, str(i))) if isinstance(names, dict) else config.CLASS_ID_TO_NAME.get(i, str(i))
        p_i = _num(p_arr[i]) if i < len(p_arr) else None
        r_i = _num(r_arr[i]) if i < len(r_arr) else None
        f1_i = None
        if p_i is not None and r_i is not None and (p_i + r_i) > 0:
            f1_i = 2 * p_i * r_i / (p_i + r_i)
        per_class.append({
            "class_id": i,
            "class_name": name,
            "precision": p_i,
            "recall": r_i,
            "f1_score": f1_i,
            "ap50": _num(ap50_arr[i]) if i < len(ap50_arr) else None,
            "ap50_95": _num(ap_arr[i]) if i < len(ap_arr) else None,
        })

    # Confusion matrix
    confusion_matrix = None
    cm = getattr(metrics, "confusion_matrix", None)
    if cm is not None and getattr(cm, "matrix", None) is not None:
        mat = np.array(cm.matrix, dtype=float)
        confusion_matrix = mat.tolist()
        _save_confusion_matrix_plot(mat, names, out_dir / "confusion_matrix.png")

    # inference speed reported by Ultralytics (ms per image)
    speed = getattr(metrics, "speed", {}) or {}
    inference_ms = _num(speed.get("inference"))

    result = {
        "model": model_path,
        "data_yaml": data_yaml,
        "split": split,
        "imgsz": imgsz,
        "confidence": confidence,
        "iou": iou,
        "device": dev,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "mAP50": map50,
        "mAP50_95": map5095,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix,
        "inference_time_ms": inference_ms,
        "evaluation_wall_time_s": eval_seconds,
        "num_classes": nc,
        "ultralytics_output_dir": str(out_dir / "ultralytics_val"),
    }
    write_json(out_dir / "evaluation_metrics.json", result)
    logger.info(
        "Eval: P=%.4f R=%.4f mAP50=%.4f mAP50-95=%.4f",
        precision or 0, recall or 0, map50 or 0, map5095 or 0,
    )
    return result


def _save_confusion_matrix_plot(matrix: np.ndarray, names, out_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labels = [names.get(i, str(i)) if isinstance(names, dict) else str(names[i]) for i in range(matrix.shape[0])]
        fig, ax = plt.subplots(figsize=(8, 7))
        im = ax.imshow(matrix, cmap="Blues")
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
        ax.set_xlabel("True"); ax.set_ylabel("Predicted"); ax.set_title("Confusion Matrix")
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, f"{matrix[i, j]:.0f}", ha="center", va="center", color="black")
        fig.colorbar(im); plt.tight_layout(); fig.savefig(out_path, dpi=120); plt.close(fig)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not save confusion matrix plot: %s", exc)


def export_training_curves(results_csv: str | Path, output_dir: str | Path) -> dict:
    """Parse Ultralytics ``results.csv`` -> training/validation loss curves.

    Saves ``training_curves.png`` + ``training_curves.csv``. Returns summary.
    Missing values are preserved as NaN; nothing is fabricated.
    """
    import pandas as pd

    results_csv = Path(results_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not results_csv.exists():
        return {"available": False, "reason": f"results.csv not found: {results_csv}"}

    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]
    # normalise column names
    rename = {c: c for c in df.columns}
    df = df.rename(columns=rename)

    def find_col(*keys):
        for k in keys:
            for c in df.columns:
                if k.lower() in c.lower():
                    return c
        return None

    epoch_col = find_col("epoch")
    train_box = find_col("train/box_loss", "box_loss")
    train_cls = find_col("train/cls_loss", "cls_loss")
    train_dfl = find_col("train/dfl_loss", "dfl_loss")
    val_box = find_col("val/box_loss")
    val_cls = find_col("val/cls_loss")
    val_dfl = find_col("val/dfl_loss")

    df.to_csv(output_dir / "training_curves.csv", index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        x = df[epoch_col] if epoch_col else range(len(df))
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        # train losses
        for col, lbl in [(train_box, "box"), (train_cls, "cls"), (train_dfl, "dfl")]:
            if col: axes[0].plot(x, df[col], label=lbl)
        axes[0].set_title("Training loss"); axes[0].set_xlabel("epoch"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
        for col, lbl in [(val_box, "box"), (val_cls, "cls"), (val_dfl, "dfl")]:
            if col: axes[1].plot(x, df[col], label=lbl)
        axes[1].set_title("Validation loss"); axes[1].set_xlabel("epoch"); axes[1].legend(); axes[1].grid(True, alpha=0.3)
        plt.tight_layout(); fig.savefig(output_dir / "training_curves.png", dpi=120); plt.close(fig)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not plot training curves: %s", exc)

    return {"available": True, "epochs": int(len(df)), "csv": str(output_dir / "training_curves.csv"),
            "plot": str(output_dir / "training_curves.png")}


def load_evaluation_metrics(output_dir: str | Path | None = None) -> dict | None:
    """Load saved evaluation metrics, or None if not yet produced."""
    output_dir = Path(output_dir or (config.EVALUATIONS_DIR / "model_eval"))
    return read_json(output_dir / "evaluation_metrics.json", default=None)
