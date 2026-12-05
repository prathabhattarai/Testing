"""Integration test for the Detect page: upload -> predict -> save report.

Uses a fake detector (no model download / slow CPU inference) but exercises the
real Streamlit page flow, the real form handling, and the real database layer.
This specifically guards against a regression where the save form lived inside
the "Run detection" button branch and therefore never fired on form submit.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

import config
import src.database as database
from src.detection import Detection, PredictionResult

ROOT = config.PROJECT_ROOT


class _FakeDetector:
    model_kind = "trained road-damage model (best.pt)"
    is_trained_road_damage_model = True

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def predict_uploaded_bytes(self, data: bytes, filename: str, **kwargs) -> PredictionResult:
        det = Detection(
            class_name="Pothole",
            class_id=3,
            confidence=0.91,
            bbox=[10.0, 10.0, 40.0, 40.0],
            bbox_xywhn=[0.25, 0.25, 0.3, 0.3],
        )
        annotated = np.zeros((64, 64, 3), dtype=np.uint8)
        return PredictionResult(
            detections=[det],
            num_detections=1,
            annotated_image=annotated,
            inference_time_ms=12.5,
            image_width=64,
            image_height=64,
            model_name="fake.pt",
            source=filename,
            annotated_image_path=str(kwargs.get("save_annotated_to") or ""),
        )


def _jpeg_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (90, 90, 90)).save(buf, format="JPEG")
    return buf.getvalue()


def _button(at: AppTest, label: str):
    for button in at.button:
        if label in button.label:
            return button
    raise AssertionError(f"Button not found: {label!r}. Have: {[b.label for b in at.button]}")


def test_detect_page_saves_report(monkeypatch, tmp_path):
    # Isolate the database: page calls init_db() with no args -> module DB_PATH.
    test_db = tmp_path / "page_test.db"
    monkeypatch.setattr(database, "DB_PATH", test_db)
    monkeypatch.setattr("src.detection.RoadDamageDetector", _FakeDetector)

    at = AppTest.from_file(str(ROOT / "pages/2_Detect_Road_Damage.py"), default_timeout=60)
    at.run()
    assert not at.exception

    at.file_uploader[0].upload("road.jpg", _jpeg_bytes(), "image/jpeg")
    at.run()
    assert not at.exception

    _button(at, "Run AI detection").click()
    at.run()
    assert not at.exception

    # Result + save form must still be present after the rerun.
    assert any("Pothole" in str(m.value) for m in at.markdown)
    _button(at, "Save report to database").click()
    at.run()
    assert not at.exception

    assert any("Report saved" in str(s.value) for s in at.success)

    rows = database.list_reports(db_path=test_db)
    assert len(rows) == 1
    assert rows[0]["detection_category"] == "Pothole"
    assert rows[0]["num_detections"] == 1
    assert database.list_results_for_report(rows[0]["report_id"], db_path=test_db)
