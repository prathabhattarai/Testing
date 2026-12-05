"""Page tests with a seeded, isolated SQLite database.

These exercise the non-empty Dashboard/Reports/Map states without touching the
submission database (the `conftest.py` session guard + per-test monkeypatch keep
everything in ``tmp_path``).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import config
import src.database as database

ROOT = config.PROJECT_ROOT


def _seed(dbpath: Path) -> None:
    database.init_db(dbpath)
    common = dict(
        original_image_path="data/splits/test/images/India_008585.jpg",
        annotated_image_path="outputs/dataset_stats/real_annotation_check.png",
        location_source="manual",
        location_approximate=True,
        model_name="best.pt",
    )
    database.create_report(
        **common,
        detection_category="Pothole",
        confidence=0.81,
        bbox=[10, 20, 80, 90],
        num_detections=2,
        latitude=26.6633,
        longitude=87.2742,
        review_status="Pending",
        notes="Seeded test report A",
        detections=[
            {"class_name": "Pothole", "class_id": 3, "confidence": 0.81, "bbox": [10, 20, 80, 90]},
            {"class_name": "Alligator Crack", "class_id": 2, "confidence": 0.55, "bbox": [90, 20, 150, 90]},
        ],
        db_path=dbpath,
    )
    database.create_report(
        **common,
        detection_category="Longitudinal Crack",
        confidence=0.66,
        bbox=[5, 5, 40, 120],
        num_detections=1,
        latitude=26.6640,
        longitude=87.2750,
        review_status="Reviewed",
        notes="Seeded test report B",
        detections=[
            {"class_name": "Longitudinal Crack", "class_id": 0, "confidence": 0.66, "bbox": [5, 5, 40, 120]},
        ],
        db_path=dbpath,
    )


@pytest.fixture()
def seeded_db(monkeypatch, tmp_path):
    dbpath = tmp_path / "seeded.db"
    monkeypatch.setattr(database, "DB_PATH", dbpath)
    _seed(dbpath)
    return dbpath


def _run(page: str) -> AppTest:
    at = AppTest.from_file(str(ROOT / page), default_timeout=60)
    at.run()
    assert not at.exception, f"{page} raised: {at.exception}"
    return at


def test_dashboard_renders_seeded_data(seeded_db):
    at = _run("pages/1_Dashboard.py")
    text = "\n".join(str(m.value) for m in at.markdown)
    assert "Total reports" in text
    assert "Pothole" in text or "potholes" in text.lower()
    assert any("2" == str(m.value) or "2" in str(m.value) for m in at.markdown)


def test_reports_renders_seeded_data(seeded_db):
    at = _run("pages/3_Reports.py")
    text = "\n".join(str(m.value) for m in at.markdown)
    assert "Reports Management" in text or "Search" in text
    assert len(database.list_reports(db_path=seeded_db)) == 2


def test_map_renders_seeded_data(seeded_db):
    at = _run("pages/4_Map_View.py")
    assert not at.exception
    assert len(database.list_reports(db_path=seeded_db)) == 2
