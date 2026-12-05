"""Tests for the detection pipeline (real YOLO inference where possible)."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import config
from src.detection import (
    ModelNotAvailableError,
    RoadDamageDetector,
    _trained_checkpoint_issue,
    get_model_status,
)


def _blank_image(w=320, h=240):
    return np.full((h, w, 3), 200, np.uint8)


def test_model_status_shape():
    s = get_model_status()
    assert "trained_model_present" in s and "status" in s


def test_model_status_rejects_unloadable_checkpoint(monkeypatch, tmp_path):
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"not a YOLO checkpoint")
    monkeypatch.setattr(config, "BEST_MODEL_PATH", checkpoint)

    status = get_model_status()

    assert status["checkpoint_exists"]
    assert not status["trained_model_present"]
    assert "Could not load checkpoint" in status["validation_error"]


def test_trained_checkpoint_requires_road_damage_classes_and_training_metadata():
    valid_model = SimpleNamespace(
        task="detect",
        names=config.CLASS_ID_TO_NAME,
        ckpt={"train_args": {"data": "data/splits/data.yaml", "epochs": 20}},
    )
    wrong_model = SimpleNamespace(
        task="detect",
        names={0: "person"},
        ckpt={"train_args": {"data": "coco.yaml", "epochs": 20}},
    )
    missing_training = SimpleNamespace(task="detect", names=config.CLASS_ID_TO_NAME, ckpt={})

    assert _trained_checkpoint_issue(valid_model) is None
    assert "four RoadGuard" in _trained_checkpoint_issue(wrong_model)
    assert "lacks valid training metadata" in _trained_checkpoint_issue(missing_training)


def test_missing_model_file_raises(tmp_path):
    with pytest.raises(ModelNotAvailableError):
        RoadDamageDetector(model_path=tmp_path / "nope.pt")


def test_strict_mode_no_baseline_raises(monkeypatch, tmp_path):
    # No trained model + no baseline allowed -> clear error, never fake output
    monkeypatch.setattr(config, "BEST_MODEL_PATH", tmp_path / "none.pt")
    with pytest.raises(ModelNotAvailableError):
        RoadDamageDetector(allow_baseline=False)


def _detector_or_skip():
    """Build a real detector on CPU; skip if weights can't be obtained offline."""
    try:
        return RoadDamageDetector(device="cpu")
    except ModelNotAvailableError as exc:
        pytest.skip(f"model unavailable: {exc}")


def test_prediction_structure_real_inference():
    det = _detector_or_skip()
    res = det.predict_image(_blank_image())
    assert res.image_width == 320 and res.image_height == 240
    assert res.num_detections == len(res.detections)
    assert res.annotated_image.shape == (240, 320, 3)
    assert res.inference_time_ms >= 0
    for d in res.detections:
        assert isinstance(d.class_name, str)
        assert isinstance(d.class_id, int)
        assert 0.0 <= d.confidence <= 1.0
        assert len(d.bbox) == 4
    # no-damage images are allowed to return zero detections; never fabricated
    assert isinstance(res.num_detections, int)


def test_predict_file_and_invalid(tmp_path):
    det = _detector_or_skip()
    good = tmp_path / "road.png"
    Image.new("RGB", (200, 200), (150, 150, 150)).save(good)
    res = det.predict_file(good)
    assert res.num_detections >= 0
    # original unchanged
    assert good.exists()
    bad = tmp_path / "x.txt"; bad.write_text("hi")
    with pytest.raises(ValueError):
        det.predict_file(bad)


def test_predict_uploaded_bytes(tmp_path):
    det = _detector_or_skip()
    import io
    buf = io.BytesIO(); Image.new("RGB", (200, 200), (10, 10, 10)).save(buf, format="PNG")
    res = det.predict_uploaded_bytes(buf.getvalue(), "x.png")
    assert res.num_detections >= 0
    with pytest.raises(ValueError):
        det.predict_uploaded_bytes(b"not an image", "x.png")


def test_rgb_image_is_converted_for_ultralytics_numpy_input(monkeypatch, tmp_path):
    class _FakeModel:
        names = config.CLASS_ID_TO_NAME
        task = "detect"
        ckpt = {}

        def predict(self, **kwargs):
            self.source = kwargs["source"]
            return [SimpleNamespace(boxes=None, names=self.names)]

    model = _FakeModel()
    weights = tmp_path / "custom.pt"
    weights.write_bytes(b"test")
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda _: model))

    detector = RoadDamageDetector(model_path=weights, device="cpu")
    image_rgb = np.array([[[12, 34, 56]]], dtype=np.uint8)
    detector.predict_image(image_rgb)

    assert model.source.tolist() == [[[56, 34, 12]]]
