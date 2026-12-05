"""Map rendering tests, especially missing coordinates."""

from __future__ import annotations

from src.mapping import build_damage_map, has_valid_coordinates


def test_has_valid_coordinates():
    assert has_valid_coordinates({"latitude": 26.4, "longitude": 87.2})
    assert not has_valid_coordinates({"latitude": None, "longitude": 87.2})
    assert not has_valid_coordinates({"latitude": 26.4, "longitude": None})
    assert not has_valid_coordinates({"latitude": 999, "longitude": 0})
    assert not has_valid_coordinates({"latitude": "x", "longitude": "y"})
    assert not has_valid_coordinates({})


def test_map_with_no_reports():
    m = build_damage_map([])
    assert m.location == [20.0, 0.0]


def test_map_with_missing_coordinates():
    m = build_damage_map([{"report_id": 1, "detection_category": "Pothole", "latitude": None, "longitude": None}])
    # renders without error; no markers added
    html = m.get_root().render()
    assert "<html" in html.lower()


def test_map_with_valid_and_invalid_mixed():
    reports = [
        {"report_id": 1, "detection_category": "Pothole", "latitude": 26.45, "longitude": 87.27, "review_status": "Pending"},
        {"report_id": 2, "detection_category": "Transverse Crack", "latitude": None, "longitude": None},
    ]
    m = build_damage_map(reports)
    html = m.get_root().render()
    assert "26.45" in html or "87.27" in html
    assert round(m.location[0], 2) == 26.45


def test_map_damage_marker_uses_roadguard_class_color():
    m = build_damage_map([
        {"report_id": 1, "detection_category": "Pothole", "latitude": 26.45, "longitude": 87.27},
    ])
    assert "#EF4444" in m.get_root().render()
