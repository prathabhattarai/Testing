"""Unit + integration tests for the SQLite layer."""

from __future__ import annotations

import pytest

from src import database as db


@pytest.fixture()
def dbpath(tmp_path):
    p = tmp_path / "test.db"
    db.init_db(p)
    return p


def test_default_database_is_test_isolated():
    """conftest must redirect the default DB so page tests cannot pollute it."""
    assert "roadguard_pytest_" in str(db.DB_PATH)


def _sample_report(**kw):
    base = dict(
        original_image_path="data/x.jpg", annotated_image_path="outputs/y.png",
        detection_category="Pothole", confidence=0.87, bbox=[1, 2, 3, 4],
        num_detections=1, latitude=26.45, longitude=87.27,
        location_source="manual", location_approximate=True, model_name="best.pt",
        detections=[{"class_name": "Pothole", "class_id": 3, "confidence": 0.87, "bbox": [1, 2, 3, 4]}],
    )
    base.update(kw)
    return base


def test_init_creates_tables(dbpath):
    import sqlite3
    conn = sqlite3.connect(dbpath)
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    conn.close()
    assert {"detection_reports", "detection_results", "model_experiments"} <= tables


def test_insert_and_retrieve(dbpath):
    rid = db.create_report(**_sample_report(), db_path=dbpath)
    assert isinstance(rid, int) and rid > 0
    r = db.get_report(rid, db_path=dbpath)
    assert r["detection_category"] == "Pothole"
    assert r["confidence"] == pytest.approx(0.87)
    assert r["latitude"] == pytest.approx(26.45)
    results = db.list_results_for_report(rid, db_path=dbpath)
    assert len(results) == 1 and results[0]["damage_category"] == "Pothole"


def test_multiple_detections_one_report(dbpath):
    rid = db.create_report(**_sample_report(num_detections=2, detections=[
        {"class_name": "Pothole", "class_id": 3, "confidence": 0.9, "bbox": [1, 1, 2, 2]},
        {"class_name": "Transverse Crack", "class_id": 1, "confidence": 0.5, "bbox": [3, 3, 4, 4]},
    ]), db_path=dbpath)
    assert len(db.list_results_for_report(rid, db_path=dbpath)) == 2
    assert db.get_report(rid, db_path=dbpath)["num_detections"] == 2


def test_invalid_coordinates_become_null(dbpath):
    rid = db.create_report(**_sample_report(latitude=999, longitude=999), db_path=dbpath)
    r = db.get_report(rid, db_path=dbpath)
    assert r["latitude"] is None and r["longitude"] is None  # nothing invented


def test_missing_values_handled(dbpath):
    rid = db.create_report(detection_category="No damage", num_detections=0, db_path=dbpath)
    r = db.get_report(rid, db_path=dbpath)
    assert r["confidence"] is None and r["latitude"] is None and r["original_image_path"] is None


def test_invalid_review_status_rejected(dbpath):
    with pytest.raises(ValueError):
        db.create_report(**_sample_report(review_status="Bogus"), db_path=dbpath)


def test_update_report(dbpath):
    rid = db.create_report(**_sample_report(), db_path=dbpath)
    assert db.update_report(rid, review_status="Reviewed", notes="ok", db_path=dbpath)
    r = db.get_report(rid, db_path=dbpath)
    assert r["review_status"] == "Reviewed" and r["notes"] == "ok"
    with pytest.raises(ValueError):
        db.update_report(rid, review_status="Nope", db_path=dbpath)


def test_update_invalid_status(dbpath):
    rid = db.create_report(**_sample_report(), db_path=dbpath)
    with pytest.raises(ValueError):
        db.update_report(rid, review_status="Nope", db_path=dbpath)


def test_delete_report_cascades(dbpath):
    rid = db.create_report(**_sample_report(), db_path=dbpath)
    assert db.delete_report(rid, db_path=dbpath)
    assert db.get_report(rid, db_path=dbpath) is None
    assert db.list_results_for_report(rid, db_path=dbpath) == []
    assert not db.delete_report(rid, db_path=dbpath)


def test_search_and_filter(dbpath):
    db.create_report(**_sample_report(detection_category="Pothole", review_status="Pending"), db_path=dbpath)
    db.create_report(**_sample_report(detection_category="Alligator Crack", review_status="Reviewed"), db_path=dbpath)
    assert len(db.search_reports(query="Pothole", db_path=dbpath)) == 1
    assert len(db.search_reports(damage_type="Alligator Crack", db_path=dbpath)) == 1
    assert len(db.search_reports(review_status="Reviewed", db_path=dbpath)) == 1
    assert len(db.list_reports(db_path=dbpath)) == 2


def test_statistics(dbpath):
    db.create_report(**_sample_report(detections=[{"class_name": "Pothole", "class_id": 3, "confidence": 0.9, "bbox": [1, 1, 2, 2]}]), db_path=dbpath)
    stats = db.get_statistics(db_path=dbpath)
    assert stats["total_reports"] == 1
    assert stats["total_potholes"] == 1
    assert stats["total_detections"] == 1


def test_csv_export(dbpath):
    db.create_report(**_sample_report(), db_path=dbpath)
    reports = db.list_reports(db_path=dbpath)
    fname, data = db.export_reports_csv(reports)
    text = data.decode("utf-8")
    assert fname.endswith(".csv")
    assert "report_id" in text and "Pothole" in text
    # round-trip
    import csv, io
    rows = list(csv.DictReader(io.StringIO(text)))
    assert len(rows) == 1


def test_experiments(dbpath):
    eid = db.record_experiment(name="baseline", model_type="YOLO11n", precision=0.5, recall=0.4,
                               map50=0.45, map50_95=0.2, db_path=dbpath)
    assert eid > 0
    exps = db.list_experiments(db_path=dbpath)
    assert exps[0]["name"] == "baseline" and exps[0]["precision"] == pytest.approx(0.5)


def test_persistence_across_connections(dbpath):
    rid = db.create_report(**_sample_report(), db_path=dbpath)
    # new connection (simulating app restart)
    assert db.get_report(rid, db_path=dbpath)["report_id"] == rid
