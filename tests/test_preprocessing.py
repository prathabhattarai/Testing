"""Unit tests for image preprocessing & validation."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from src.preprocessing import (
    CLASS_COLORS_BGR, draw_detections, letterbox, load_image_cv2, preprocess_image,
    resize_image, save_annotated_image, validate_image_file, validate_uploaded_bytes,
)


def _make_png(path, w=64, h=48, color=(120, 130, 140)):
    Image.new("RGB", (w, h), color).save(path)
    return path


def test_validate_image_file_ok(tmp_path):
    p = _make_png(tmp_path / "road.png")
    res = validate_image_file(p)
    assert res.ok and res.width == 64 and res.height == 48


def test_validate_missing_file(tmp_path):
    res = validate_image_file(tmp_path / "nope.png")
    assert not res.ok


def test_validate_bad_extension(tmp_path):
    p = tmp_path / "road.txt"
    p.write_text("not an image")
    assert not validate_image_file(p).ok


def test_validate_corrupt_image(tmp_path):
    p = tmp_path / "bad.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"garbage" * 10)
    assert not validate_image_file(p).ok


def test_validate_empty_file(tmp_path):
    p = tmp_path / "empty.jpg"
    p.write_bytes(b"")
    assert not validate_image_file(p).ok


def test_validate_too_small(tmp_path):
    p = _make_png(tmp_path / "tiny.png", w=8, h=8)
    assert not validate_image_file(p).ok


def test_validate_uploaded_bytes():
    buf = io.BytesIO(); Image.new("RGB", (50, 50), (1, 2, 3)).save(buf, format="PNG")
    ok = validate_uploaded_bytes(buf.getvalue(), "x.png")
    assert ok.ok
    assert not validate_uploaded_bytes(buf.getvalue(), "x.gif").ok
    assert not validate_uploaded_bytes(b"notimage", "x.png").ok
    tiny = io.BytesIO(); Image.new("RGB", (8, 8), (1, 2, 3)).save(tiny, format="PNG")
    small = validate_uploaded_bytes(tiny.getvalue(), "tiny.png")
    assert not small.ok and "too small" in small.message


def test_load_image_cv2_rgb(tmp_path):
    p = _make_png(tmp_path / "road.png", color=(10, 20, 30))
    img = load_image_cv2(p)
    assert img.shape == (48, 64, 3)
    assert img[0, 0].tolist() == [10, 20, 30]  # RGB order


def test_resize_and_letterbox():
    img = np.zeros((100, 200, 3), np.uint8)
    assert resize_image(img, 50, 50).shape == (50, 50, 3)
    out = letterbox(img, 640)
    assert out.shape == (640, 640, 3)


def test_preprocess_image_grayscale_and_alpha():
    gray = np.zeros((30, 30), np.uint8)
    out = preprocess_image(gray, size=64)
    assert out.shape == (64, 64, 3)
    rgba = np.zeros((30, 30, 4), np.uint8)
    assert preprocess_image(rgba, size=64).shape == (64, 64, 3)


def test_draw_detections_and_save(tmp_path):
    img = np.full((100, 100, 3), 255, np.uint8)
    dets = [{"class_id": 3, "class_name": "Pothole", "confidence": 0.9, "bbox": [10, 10, 50, 50]}]
    ann = draw_detections(img, dets)
    assert ann.shape == img.shape and ann.sum() != img.sum()  # something was drawn
    out = save_annotated_image(ann, tmp_path / "out" / "a.png")
    assert out.exists()
    # original untouched
    assert img.sum() == 255 * 100 * 100 * 3


def test_detection_boxes_use_canonical_damage_colors():
    img = np.zeros((40, 40, 3), np.uint8)
    colors_rgb = {
        0: (56, 189, 248),
        1: (167, 139, 250),
        2: (255, 176, 32),
        3: (239, 68, 68),
    }
    for class_id, expected_rgb in colors_rgb.items():
        annotated = draw_detections(img, [{
            "class_id": class_id,
            "class_name": "damage",
            "confidence": 0.9,
            "bbox": [5, 5, 30, 30],
        }])
        assert tuple(annotated[5, 10]) == expected_rgb
        assert CLASS_COLORS_BGR[class_id] == expected_rgb[::-1]
