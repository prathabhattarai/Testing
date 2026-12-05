"""Prediction pipeline wrapping Ultralytics YOLO11.

Returns structured detections: damage class, class id, confidence, bounding
box, count, annotated image, and inference time. Never fabricates results.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

import config
from src.preprocessing import (
    draw_detections,
    save_annotated_image,
    validate_image_file,
    validate_uploaded_bytes,
    load_image_cv2,
)
from src.training import select_device
from src.utils import get_logger

logger = get_logger(__name__)


class ModelNotAvailableError(RuntimeError):
    """Raised when no trained (or baseline) model weights can be loaded."""


@dataclass
class Detection:
    class_name: str
    class_id: int
    confidence: float
    bbox: list[float]            # [x_min, y_min, x_max, y_max] in pixels
    # normalised variant [x_center, y_center, width, height] in [0,1]
    bbox_xywhn: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PredictionResult:
    detections: list[Detection]
    num_detections: int
    annotated_image: np.ndarray
    inference_time_ms: float
    image_width: int
    image_height: int
    model_name: str
    source: str = ""
    annotated_image_path: str | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["annotated_image"] = None  # don't serialise the array
        return d

    def detections_as_dicts(self) -> list[dict]:
        return [det.to_dict() for det in self.detections]


class RoadDamageDetector:
    """Thin, reusable wrapper around a Ultralytics YOLO model."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        confidence: float = config.DEFAULT_CONFIDENCE,
        iou: float = config.DEFAULT_IOU,
        device: str = config.DEFAULT_DEVICE,
        allow_baseline: bool = True,
    ) -> None:
        self.confidence = confidence
        self.iou = iou
        self.device = select_device(device)
        self.model_path = self._resolve_model_path(model_path, allow_baseline)
        self._model = None
        self._load()

    # -- model resolution -------------------------------------------------
    @staticmethod
    def _resolve_model_path(model_path: str | Path | None, allow_baseline: bool) -> str:
        if model_path is not None:
            p = Path(model_path)
            if p.exists():
                return str(p)
            raise ModelNotAvailableError(f"Model weights not found: {p}")
        # Prefer trained project model.
        if config.BEST_MODEL_PATH.exists():
            return str(config.BEST_MODEL_PATH)
        if allow_baseline:
            # Fall back to COCO-pretrained YOLO11n *clearly labelled* as a
            # baseline. Prefer a cached local copy; Ultralytics downloads it
            # on first use. It is NOT a road-damage-trained model.
            logger.warning(
                "No trained model at %s; using COCO-pretrained baseline '%s'.",
                config.BEST_MODEL_PATH, config.YOLO_BASE_MODEL,
            )
            cached = config.PRETRAINED_MODELS_DIR / config.YOLO_BASE_MODEL
            return str(cached) if cached.exists() else config.YOLO_BASE_MODEL
        raise ModelNotAvailableError(
            f"No trained model found at {config.BEST_MODEL_PATH}. "
            "Run model training first (see README)."
        )

    @property
    def is_trained_road_damage_model(self) -> bool:
        """True only if running the project's trained best.pt."""
        return Path(self.model_path).resolve() == config.BEST_MODEL_PATH.resolve()

    @property
    def model_kind(self) -> str:
        if self.is_trained_road_damage_model:
            return "trained road-damage model (best.pt)"
        if self.model_path == config.YOLO_BASE_MODEL or Path(self.model_path).name == config.YOLO_BASE_MODEL:
            return "COCO-pretrained baseline (NOT road-damage trained)"
        return f"custom weights ({Path(self.model_path).name})"

    def _load(self) -> None:
        try:
            from ultralytics import YOLO

            self._model = YOLO(self.model_path)
        except Exception as exc:  # noqa: BLE001
            raise ModelNotAvailableError(f"Failed to load model '{self.model_path}': {exc}") from exc

        # Guard against an 80-class COCO checkpoint accidentally placed at
        # models/trained/best.pt: it must not be presented as a road-damage model.
        if self.is_trained_road_damage_model:
            issue = _trained_checkpoint_issue(self._model)
            if issue:
                raise ModelNotAvailableError(issue)
        logger.info("Loaded model '%s' on device %s", self.model_path, self.device)

    # -- inference --------------------------------------------------------
    def predict_image(
        self,
        image_rgb: np.ndarray,
        confidence: float | None = None,
        iou: float | None = None,
        save_annotated_to: str | Path | None = None,
        source: str = "",
    ) -> PredictionResult:
        """Run inference on an RGB image array."""
        if self._model is None:
            raise ModelNotAvailableError("Model is not loaded.")
        if image_rgb is None or image_rgb.size == 0:
            raise ValueError("Empty image provided.")
        if image_rgb.ndim == 2:
            image_rgb = np.stack([image_rgb] * 3, axis=-1)
        elif image_rgb.shape[2] == 4:
            image_rgb = image_rgb[:, :, :3]

        conf = self.confidence if confidence is None else confidence
        iou_t = self.iou if iou is None else iou
        h, w = image_rgb.shape[:2]

        start = time.perf_counter()
        # Ultralytics interprets NumPy images as BGR; user uploads and our
        # image loaders provide RGB. Convert only the inference copy so the
        # original RGB pixels remain correct for annotation and display.
        image_bgr = np.ascontiguousarray(image_rgb[:, :, ::-1])
        results = self._model.predict(
            source=image_bgr,
            conf=conf,
            iou=iou_t,
            device=self.device,
            verbose=False,
        )
        inference_ms = (time.perf_counter() - start) * 1000.0

        detections: list[Detection] = []
        result = results[0] if results else None
        names = getattr(result, "names", None) or config.CLASS_ID_TO_NAME
        if result is not None and result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes
            xyxy = boxes.xyxy.cpu().numpy()
            xywhn = boxes.xywhn.cpu().numpy() if boxes.xywhn is not None else np.zeros((len(xyxy), 4))
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            for i in range(len(xyxy)):
                cid = int(clss[i])
                name = names.get(cid, config.CLASS_ID_TO_NAME.get(cid, str(cid))) if isinstance(names, dict) else str(names[cid])
                detections.append(
                    Detection(
                        class_name=str(name),
                        class_id=cid,
                        confidence=float(confs[i]),
                        bbox=[float(v) for v in xyxy[i].tolist()],
                        bbox_xywhn=[float(v) for v in xywhn[i].tolist()],
                    )
                )

        annotated = draw_detections(image_rgb, [d.to_dict() for d in detections], class_names=config.CLASS_ID_TO_NAME)
        annotated_path = None
        if save_annotated_to is not None:
            annotated_path = str(save_annotated_image(annotated, save_annotated_to))

        return PredictionResult(
            detections=detections,
            num_detections=len(detections),
            annotated_image=annotated,
            inference_time_ms=inference_ms,
            image_width=w,
            image_height=h,
            model_name=Path(self.model_path).name,
            source=source,
            annotated_image_path=annotated_path,
        )

    def predict_file(self, image_path: str | Path, **kwargs) -> PredictionResult:
        """Validate + load an image file and run inference. Original unchanged."""
        p = Path(image_path)
        validation = validate_image_file(p)
        if not validation.ok:
            raise ValueError(validation.message)
        image_rgb = load_image_cv2(p, color=True)
        return self.predict_image(image_rgb, source=str(p), **kwargs)

    def predict_uploaded_bytes(
        self, data: bytes, filename: str, **kwargs
    ) -> PredictionResult:
        """Run inference on raw uploaded bytes (e.g. Streamlit uploader)."""
        validation = validate_uploaded_bytes(data, filename)
        if not validation.ok:
            raise ValueError(validation.message)
        import io

        from PIL import Image

        with Image.open(io.BytesIO(data)) as im:
            image_rgb = np.array(im.convert("RGB"))
        return self.predict_image(image_rgb, source=filename, **kwargs)


def _trained_checkpoint_issue(model) -> str | None:
    """Return why a checkpoint cannot be verified as a trained RoadGuard model."""
    names = getattr(model, "names", None)
    expected = {int(class_id): name for class_id, name in config.CLASS_ID_TO_NAME.items()}
    try:
        actual = (
            {int(class_id): str(name) for class_id, name in names.items()}
            if isinstance(names, dict)
            else {}
        )
    except (TypeError, ValueError):
        actual = {}
    if getattr(model, "task", None) != "detect":
        return f"Expected an object-detection checkpoint, found task {getattr(model, 'task', None)!r}."
    if actual != expected:
        return (
            "The checkpoint does not contain the four RoadGuard road-damage classes "
            f"(found {actual or 'no class names'}). Re-train or replace the weights."
        )

    checkpoint = getattr(model, "ckpt", None) or {}
    train_args = checkpoint.get("train_args") if isinstance(checkpoint, dict) else None
    data_yaml = train_args.get("data") if isinstance(train_args, dict) else None
    epochs = train_args.get("epochs") if isinstance(train_args, dict) else None
    try:
        epochs = int(epochs)
    except (TypeError, ValueError):
        epochs = 0
    if not isinstance(data_yaml, str) or not data_yaml.strip() or epochs < 1:
        return (
            "The checkpoint has the expected class names but lacks valid training metadata. "
            "It cannot be verified as a trained road-damage model."
        )
    return None


@lru_cache(maxsize=4)
def _inspect_trained_checkpoint(path: str, size: int, modified_ns: int) -> str | None:
    """Load and verify checkpoint metadata once per unchanged file."""
    del size, modified_ns
    try:
        from ultralytics import YOLO

        model = YOLO(path)
        return _trained_checkpoint_issue(model)
    except Exception as exc:  # noqa: BLE001
        return f"Could not load checkpoint '{path}': {exc}"


def get_model_status() -> dict:
    """Report whether the configured checkpoint loads and verifies as trained."""
    checkpoint = config.BEST_MODEL_PATH.resolve()
    if not checkpoint.is_file():
        return {
            "trained_model_present": False,
            "checkpoint_exists": False,
            "trained_model_path": str(checkpoint),
            "baseline_model": config.YOLO_BASE_MODEL,
            "status": "setup required (no trained model)",
            "validation_error": None,
        }

    stat = checkpoint.stat()
    validation_error = _inspect_trained_checkpoint(
        str(checkpoint), stat.st_size, stat.st_mtime_ns
    )
    trained = validation_error is None
    return {
        "trained_model_present": trained,
        "checkpoint_exists": True,
        "trained_model_path": str(config.BEST_MODEL_PATH),
        "baseline_model": config.YOLO_BASE_MODEL,
        "status": "trained road-damage model ready" if trained else "checkpoint verification failed",
        "validation_error": validation_error,
    }
