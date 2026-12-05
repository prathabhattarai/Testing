"""Central configuration for RoadGuard AI.

All reusable settings live here so nothing important is hardcoded inside
individual modules. Paths are resolved relative to the project root using
:mod:`pathlib`, so the project works on any machine (including Fedora Linux)
without absolute paths.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent

DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"
DATA_LOCAL_IMAGES_DIR: Path = DATA_DIR / "local_images"
DATA_ANNOTATIONS_DIR: Path = DATA_DIR / "annotations"
DATA_SPLITS_DIR: Path = DATA_DIR / "splits"

MODELS_DIR: Path = PROJECT_ROOT / "models"
PRETRAINED_MODELS_DIR: Path = MODELS_DIR / "pretrained"
TRAINED_MODELS_DIR: Path = MODELS_DIR / "trained"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
PREDICTIONS_DIR: Path = OUTPUTS_DIR / "predictions"
ANNOTATED_IMAGES_DIR: Path = OUTPUTS_DIR / "annotated_images"
REPORTS_DIR: Path = OUTPUTS_DIR / "reports"
EVALUATIONS_DIR: Path = OUTPUTS_DIR / "evaluations"

DATABASE_DIR: Path = PROJECT_ROOT / "database"
# Optional override (useful for isolated demos/tests); defaults to the project DB.
DATABASE_PATH: Path = Path(
    os.environ.get("ROADGUARD_DB_PATH", str(DATABASE_DIR / "roadguard.db"))
)

# Uploaded originals are stored untouched; processed copies go elsewhere.
UPLOADS_DIR: Path = DATA_PROCESSED_DIR / "uploads"
PROCESSED_IMAGES_DIR: Path = DATA_PROCESSED_DIR / "images"

# ---------------------------------------------------------------------------
# Model settings
# ---------------------------------------------------------------------------
# Ultralytics YOLO11 nano is the required starting point (pretrained on COCO).
YOLO_BASE_MODEL: str = "yolo11n.pt"

# Where the trained road-damage model is expected once training is done.
BEST_MODEL_PATH: Path = TRAINED_MODELS_DIR / "best.pt"
LAST_MODEL_PATH: Path = TRAINED_MODELS_DIR / "last.pt"

# Training defaults (all overridable from the CLI / UI).
DEFAULT_EPOCHS: int = 100
DEFAULT_IMGSZ: int = 640
DEFAULT_BATCH_SIZE: int = 16
DEFAULT_LEARNING_RATE: float = 0.01
DEFAULT_CONFIDENCE: float = 0.05
DEFAULT_IOU: float = 0.45
DEFAULT_WORKERS: int = 4

# Device selection: "auto" picks GPU when available, otherwise CPU.
DEFAULT_DEVICE: str = "auto"

# ---------------------------------------------------------------------------
# Dataset settings
# ---------------------------------------------------------------------------
# The four road-damage classes we train/evaluate on (RDD2022 subset).
DAMAGE_CLASSES: list[str] = [
    "Longitudinal Crack",  # D00
    "Transverse Crack",    # D10
    "Alligator Crack",     # D20
    "Pothole",             # D40
]

# RDD2022 native label codes mapped to our class indices.
RDD2022_LABEL_MAP: dict[str, int] = {
    "D00": 0,  # Longitudinal Crack
    "D10": 1,  # Transverse Crack
    "D20": 2,  # Alligator Crack
    "D40": 3,  # Pothole
}

CLASS_ID_TO_NAME: dict[int, str] = {i: name for i, name in enumerate(DAMAGE_CLASSES)}
CLASS_NAME_TO_ID: dict[str, int] = {name: i for i, name in enumerate(DAMAGE_CLASSES)}

# Split ratios for train/val/test. Splitting is done per-image to prevent
# data leakage between splits.
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15
RANDOM_SEED: int = 42

# data.yaml location produced by the dataset converter.
DATA_YAML_PATH: Path = DATA_SPLITS_DIR / "data.yaml"

# ---------------------------------------------------------------------------
# Database settings
# ---------------------------------------------------------------------------
REVIEW_STATUSES: list[str] = [
    "Pending",
    "Reviewed",
    "Incorrect Detection",
    "Requires Inspection",
]
DEFAULT_REVIEW_STATUS: str = "Pending"

# ---------------------------------------------------------------------------
# Image settings
# ---------------------------------------------------------------------------
ALLOWED_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png")
MAX_UPLOAD_BYTES: int = 15 * 1024 * 1024  # 15 MB
# Smallest acceptable uploaded image (width/height in pixels).
MIN_IMAGE_SIZE: int = 32

# ---------------------------------------------------------------------------
# App metadata
# ---------------------------------------------------------------------------
APP_NAME: str = "RoadGuard AI"
APP_TAGLINE: str = "Intelligent Road Damage Detection and Reporting System"
APP_VERSION: str = "1.0.0"


def ensure_directories() -> None:
    """Create all runtime directories if they do not yet exist."""
    for directory in (
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR,
        DATA_LOCAL_IMAGES_DIR,
        DATA_ANNOTATIONS_DIR,
        DATA_SPLITS_DIR,
        PRETRAINED_MODELS_DIR,
        TRAINED_MODELS_DIR,
        PREDICTIONS_DIR,
        ANNOTATED_IMAGES_DIR,
        REPORTS_DIR,
        EVALUATIONS_DIR,
        DATABASE_DIR,
        UPLOADS_DIR,
        PROCESSED_IMAGES_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
