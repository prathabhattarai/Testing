"""YOLO11 model training.

- Starts from a pretrained YOLO11 nano model (``yolo11n.pt``).
- GPU when available, automatic CPU fallback.
- Configurable epochs / image size / batch size / learning rate.
- Saves checkpoints, best model as ``best.pt``, last as ``last.pt``.
- Records training results (metrics + args + environment) to JSON.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import config
from src.utils import get_logger, write_json

logger = get_logger(__name__)


def select_device(requested: str = config.DEFAULT_DEVICE) -> str:
    """Return a device string for Ultralytics. 'auto' -> GPU if available else CPU."""
    import torch

    if requested not in (None, "", "auto"):
        return str(requested)
    if torch.cuda.is_available():
        return "0"
    # Apple Silicon MPS support
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class TrainingConfig:
    data_yaml: Path = config.DATA_YAML_PATH
    base_model: str = config.YOLO_BASE_MODEL
    epochs: int = config.DEFAULT_EPOCHS
    imgsz: int = config.DEFAULT_IMGSZ
    batch_size: int = config.DEFAULT_BATCH_SIZE
    learning_rate: float = config.DEFAULT_LEARNING_RATE
    device: str = config.DEFAULT_DEVICE
    workers: int = config.DEFAULT_WORKERS
    project: Path = config.TRAINED_MODELS_DIR / "runs"
    name: str = "roadguard_yolo11n"
    patience: int = 30
    seed: int = config.RANDOM_SEED
    pretrained: bool = True
    # data augmentation knobs (Ultralytics built-ins)
    augment: bool = True
    hsv_h: float = 0.015
    hsv_s: float = 0.7
    hsv_v: float = 0.4
    flipud: float = 0.0
    fliplr: float = 0.5
    mosaic: float = 1.0
    degrees: float = 0.0
    translate: float = 0.1
    scale: float = 0.5

    def validate(self) -> None:
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if self.imgsz < 32:
            raise ValueError("imgsz must be >= 32")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        if not Path(self.data_yaml).exists():
            raise FileNotFoundError(f"data.yaml not found: {self.data_yaml}")


def _locate_base_model(base_model: str) -> str:
    """Return a local path if we've cached the base weights, else the name.

    Ultralytics will download pretrained weights on first use. We cache them
    under ``models/pretrained`` when possible.
    """
    local = config.PRETRAINED_MODELS_DIR / base_model
    if local.exists():
        return str(local)
    return base_model


def train_model(cfg: TrainingConfig) -> dict:
    """Train a YOLO11 model. Returns a results summary dict."""
    from ultralytics import YOLO

    cfg.validate()
    config.ensure_directories()

    device = select_device(cfg.device)
    logger.info("Training device: %s", device)

    base = _locate_base_model(cfg.base_model)
    model = YOLO(base)

    # Cache the pretrained base weights for offline reuse if just downloaded.
    try:
        candidate = Path(base)
        if not candidate.exists():
            downloaded = Path(cfg.base_model)
            if downloaded.exists():
                shutil.copy2(downloaded, config.PRETRAINED_MODELS_DIR / cfg.base_model)
    except OSError:
        pass

    run_project = Path(cfg.project)
    run_project.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Starting training: epochs=%s imgsz=%s batch=%s lr=%s device=%s data=%s",
        cfg.epochs, cfg.imgsz, cfg.batch_size, cfg.learning_rate, device, cfg.data_yaml,
    )

    results = model.train(
        data=str(cfg.data_yaml),
        epochs=cfg.epochs,
        imgsz=cfg.imgsz,
        batch=cfg.batch_size,
        lr0=cfg.learning_rate,
        device=device,
        workers=cfg.workers,
        project=str(run_project),
        name=cfg.name,
        exist_ok=True,
        pretrained=cfg.pretrained,
        seed=cfg.seed,
        patience=cfg.patience,
        verbose=True,
        # augmentation
        augment=cfg.augment,
        hsv_h=cfg.hsv_h, hsv_s=cfg.hsv_s, hsv_v=cfg.hsv_v,
        flipud=cfg.flipud, fliplr=cfg.fliplr, mosaic=cfg.mosaic,
        degrees=cfg.degrees, translate=cfg.translate, scale=cfg.scale,
    )

    # ---- locate outputs -------------------------------------------------
    save_dir = Path(getattr(results, "save_dir", run_project / cfg.name))
    best_src = save_dir / "weights" / "best.pt"
    last_src = save_dir / "weights" / "last.pt"

    config.TRAINED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_dst = config.BEST_MODEL_PATH
    last_dst = config.LAST_MODEL_PATH
    if best_src.exists():
        shutil.copy2(best_src, best_dst)
        logger.info("Best model saved to %s", best_dst)
    else:
        logger.warning("best.pt not found at %s", best_src)
    if last_src.exists():
        shutil.copy2(last_src, last_dst)

    # ---- training metrics ----------------------------------------------
    summary: dict = {
        "save_dir": str(save_dir),
        "best_model": str(best_dst) if best_dst.exists() else None,
        "last_model": str(last_dst) if last_dst.exists() else None,
        "base_model": cfg.base_model,
        "device": device,
        "epochs": cfg.epochs,
        "imgsz": cfg.imgsz,
        "batch_size": cfg.batch_size,
        "learning_rate": cfg.learning_rate,
        "data_yaml": str(cfg.data_yaml),
        "results_csv": str(save_dir / "results.csv") if (save_dir / "results.csv").exists() else None,
    }

    # Pull final metrics from Ultralytics results object when available.
    try:
        metrics = getattr(results, "results_dict", {}) or {}
        summary["final_metrics"] = {k: float(v) for k, v in metrics.items() if _is_number(v)}
    except Exception:  # noqa: BLE001
        summary["final_metrics"] = {}

    # Persist training results for the Model Performance page.
    training_record_path = config.EVALUATIONS_DIR / "training_results.json"
    write_json(training_record_path, summary)
    summary["training_results_path"] = str(training_record_path)
    return summary


def _is_number(v) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def load_training_results(path: Path | None = None) -> dict | None:
    """Load recorded training results JSON, or None if not present."""
    path = path or (config.EVALUATIONS_DIR / "training_results.json")
    if not Path(path).exists():
        return None
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
