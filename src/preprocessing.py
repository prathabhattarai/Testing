"""Image loading, validation, preprocessing, and detection visualisation.

Original images are never modified. All derived/processed images are written
to separate output directories.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

import config
from src.ui import DAMAGE_CLASS_COLORS
from src.utils import get_logger

logger = get_logger(__name__)

# Consistent per-class colours (BGR for OpenCV). Index == class id.
CLASS_COLORS_BGR: dict[int, tuple[int, int, int]] = {
    class_id: tuple(
        int(DAMAGE_CLASS_COLORS[name].lstrip("#")[index:index + 2], 16)
        for index in (4, 2, 0)
    )
    for class_id, name in enumerate(config.DAMAGE_CLASSES)
}
DEFAULT_COLOR_BGR = (190, 180, 170)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
@dataclass
class ImageValidationResult:
    ok: bool
    message: str
    width: int = 0
    height: int = 0
    path: str = ""


def validate_image_file(
    path: str | Path,
    allowed_extensions: tuple[str, ...] = config.ALLOWED_IMAGE_EXTENSIONS,
    max_bytes: int = config.MAX_UPLOAD_BYTES,
    min_size: int = config.MIN_IMAGE_SIZE,
) -> ImageValidationResult:
    """Validate that ``path`` is a real, readable image of an allowed type."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return ImageValidationResult(False, f"File not found: {p}", path=str(p))
    if p.suffix.lower() not in allowed_extensions:
        return ImageValidationResult(
            False,
            f"Unsupported extension '{p.suffix}'. Allowed: {', '.join(allowed_extensions)}",
            path=str(p),
        )
    size = p.stat().st_size
    if size == 0:
        return ImageValidationResult(False, "File is empty (0 bytes).", path=str(p))
    if size > max_bytes:
        return ImageValidationResult(
            False, f"File too large ({size} bytes); max {max_bytes} bytes.", path=str(p)
        )
    try:
        with Image.open(p) as img:
            img.verify()  # detect truncated/corrupt files
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return ImageValidationResult(False, f"Not a valid image: {exc}", path=str(p))
    try:
        with Image.open(p) as img:
            width, height = img.size
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return ImageValidationResult(False, f"Could not read dimensions: {exc}", path=str(p))
    if width < min_size or height < min_size:
        return ImageValidationResult(
            False, f"Image too small ({width}x{height}); min {min_size}px.", width, height, str(p)
        )
    return ImageValidationResult(True, "OK", width, height, str(p))


def validate_uploaded_bytes(
    data: bytes,
    filename: str,
    allowed_extensions: tuple[str, ...] = config.ALLOWED_IMAGE_EXTENSIONS,
    max_bytes: int = config.MAX_UPLOAD_BYTES,
    min_size: int = config.MIN_IMAGE_SIZE,
) -> ImageValidationResult:
    """Validate raw uploaded bytes (e.g. from a Streamlit uploader)."""
    if not filename or Path(filename).suffix.lower() not in allowed_extensions:
        return ImageValidationResult(
            False, f"Unsupported extension. Allowed: {', '.join(allowed_extensions)}"
        )
    if not data:
        return ImageValidationResult(False, "Uploaded file is empty.")
    if len(data) > max_bytes:
        return ImageValidationResult(False, f"File too large; max {max_bytes} bytes.")
    try:
        img = Image.open(io.BytesIO(data))
        img.verify()
        img = Image.open(io.BytesIO(data))
        width, height = img.size
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return ImageValidationResult(False, f"Not a valid image: {exc}")
    if width < min_size or height < min_size:
        return ImageValidationResult(
            False, f"Image too small ({width}x{height}); min {min_size}px.", width, height, filename
        )
    return ImageValidationResult(True, "OK", width, height, filename)


# ---------------------------------------------------------------------------
# Loading / preprocessing
# ---------------------------------------------------------------------------
def load_image_cv2(path: str | Path, color: bool = True) -> np.ndarray:
    """Load an image with OpenCV as RGB (or grayscale). Raises on failure."""
    p = Path(path)
    flag = cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE
    img = cv2.imread(str(p), flag)
    if img is None:
        raise ValueError(f"OpenCV could not read image: {p}")
    if color:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def load_image_pil(path: str | Path) -> Image.Image:
    """Load an image with Pillow in RGB mode. Raises on failure."""
    try:
        with Image.open(path) as img:
            return img.convert("RGB").copy()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Could not load image {path}: {exc}") from exc


def resize_image(img: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize to exact (width, height)."""
    if width <= 0 or height <= 0:
        raise ValueError("width/height must be positive")
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)


def letterbox(img: np.ndarray, size: int, color: tuple[int, int, int] = (114, 114, 114)) -> np.ndarray:
    """Resize preserving aspect ratio and pad to a square ``size`` (YOLO style)."""
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size, 3), color, dtype=np.uint8)
    top = (size - new_h) // 2
    left = (size - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas


def preprocess_image(img: np.ndarray, size: int = config.DEFAULT_IMGSZ) -> np.ndarray:
    """Convert colour handling + letterbox-resize. Input RGB -> output RGB uint8."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    img = np.ascontiguousarray(img, dtype=np.uint8)
    return letterbox(img, size)


def to_normalized_tensor(img_rgb: np.ndarray):
    """RGB uint8 HxWx3 -> normalised torch float tensor CxHxW in [0,1]."""
    import torch

    arr = img_rgb.astype(np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr)


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------
def draw_detections(
    img_rgb: np.ndarray,
    detections: list[dict],
    class_names: dict[int, str] | None = None,
) -> np.ndarray:
    """Return an annotated copy (RGB) with bounding boxes + labels.

    Each detection dict needs: class_id, class_name, confidence, bbox
    (bbox = [x_min, y_min, x_max, y_max] in pixels of ``img_rgb``).
    """
    names = class_names or config.CLASS_ID_TO_NAME
    canvas = cv2.cvtColor(img_rgb.copy(), cv2.COLOR_RGB2BGR)
    h, w = canvas.shape[:2]
    thickness = max(1, int(round(min(h, w) / 400)))
    font_scale = max(0.4, min(h, w) / 1000.0)

    for det in detections:
        cid = int(det.get("class_id", 0))
        color = CLASS_COLORS_BGR.get(cid, DEFAULT_COLOR_BGR)
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
        x1 = max(0, min(x1, w - 1)); x2 = max(0, min(x2, w - 1))
        y1 = max(0, min(y1, h - 1)); y2 = max(0, min(y2, h - 1))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        label = f"{det.get('class_name', names.get(cid, str(cid)))} {det.get('confidence', 0.0):.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        ty1 = max(0, y1 - th - baseline - 2)
        cv2.rectangle(canvas, (x1, ty1), (x1 + tw + 2, y1), color, -1)
        cv2.putText(canvas, label, (x1 + 1, y1 - baseline - 1),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def save_annotated_image(img_rgb: np.ndarray, out_path: str | Path) -> Path:
    """Save an RGB image to ``out_path`` (original files are never touched)."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(p), bgr):
        raise IOError(f"Failed to write image: {p}")
    return p
