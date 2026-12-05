"""SQLite persistence layer for RoadGuard AI.

- Automatically creates tables.
- Reusable CRUD functions.
- Parameterised SQL only (no string interpolation of user data).
- Graceful handling of missing values.
- Safe image path storage (relative to project root where possible).
- CSV export.

Schema
------
detection_reports : one row per submitted report (an uploaded road image)
detection_results : one row per detected object belonging to a report
model_experiments : optional experiment tracking for evaluation runs
"""

from __future__ import annotations

import csv
import io
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import config
from src.utils import get_logger

logger = get_logger(__name__)

DB_PATH: Path = config.DATABASE_PATH

REVIEW_STATUSES: list[str] = config.REVIEW_STATUSES

_SCHEMA = """
CREATE TABLE IF NOT EXISTS detection_reports (
    report_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    report_uuid         TEXT NOT NULL UNIQUE,
    original_image_path TEXT,
    annotated_image_path TEXT,
    detection_category  TEXT,
    confidence          REAL,
    bbox_x_min          REAL,
    bbox_y_min          REAL,
    bbox_x_max          REAL,
    bbox_y_max          REAL,
    num_detections      INTEGER NOT NULL DEFAULT 0,
    latitude            REAL,
    longitude           REAL,
    location_source     TEXT NOT NULL DEFAULT 'unknown',
    location_approximate INTEGER NOT NULL DEFAULT 1,
    timestamp           TEXT NOT NULL,
    review_status       TEXT NOT NULL DEFAULT 'Pending',
    model_name          TEXT,
    notes               TEXT
);

CREATE TABLE IF NOT EXISTS detection_results (
    result_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    report_id           INTEGER NOT NULL,
    damage_category     TEXT NOT NULL,
    class_id            INTEGER,
    confidence          REAL,
    bbox_x_min          REAL,
    bbox_y_min          REAL,
    bbox_x_max          REAL,
    bbox_y_max          REAL,
    bbox_x_center_norm  REAL,
    bbox_y_center_norm  REAL,
    bbox_w_norm         REAL,
    bbox_h_norm         REAL,
    FOREIGN KEY (report_id) REFERENCES detection_reports(report_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS model_experiments (
    experiment_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    name                TEXT NOT NULL,
    model_type          TEXT,
    model_path          TEXT,
    dataset             TEXT,
    precision           REAL,
    recall              REAL,
    f1_score            REAL,
    map50               REAL,
    map50_95            REAL,
    inference_time_ms   REAL,
    created_at          TEXT NOT NULL,
    metrics_json        TEXT,
    artifacts_dir       TEXT
);

CREATE INDEX IF NOT EXISTS idx_reports_status ON detection_reports(review_status);
CREATE INDEX IF NOT EXISTS idx_reports_category ON detection_reports(detection_category);
CREATE INDEX IF NOT EXISTS idx_reports_timestamp ON detection_reports(timestamp);
CREATE INDEX IF NOT EXISTS idx_results_report ON detection_results(report_id);
CREATE INDEX IF NOT EXISTS idx_results_category ON detection_results(damage_category);
"""


# ---------------------------------------------------------------------------
# Connection management
# ---------------------------------------------------------------------------
def _db_path(db_path: str | Path | None = None) -> Path:
    p = Path(db_path or DB_PATH)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


@contextmanager
def get_connection(db_path: str | Path | None = None):
    """Context-managed SQLite connection with row access + FK enforcement."""
    conn = sqlite3.connect(str(_db_path(db_path)))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path | None = None) -> Path:
    """Create tables if they do not exist. Safe to call on every startup."""
    with get_connection(db_path) as conn:
        conn.executescript(_SCHEMA)
    path = _db_path(db_path)
    logger.info("Database initialised at %s", path)
    return path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_path_str(path: str | Path | None) -> str | None:
    """Store image references safely: relative to project root when possible."""
    if path is None:
        return None
    p = Path(path)
    try:
        return str(p.resolve().relative_to(config.PROJECT_ROOT))
    except (ValueError, OSError):
        return str(p)


def _validate_lat_lon(latitude: float | None, longitude: float | None) -> tuple[float | None, float | None]:
    """Return (lat, lon) or (None, None) if invalid. Never invents coordinates."""
    if latitude is None or longitude is None:
        return None, None
    try:
        lat = float(latitude); lon = float(longitude)
    except (TypeError, ValueError):
        return None, None
    if not (-90.0 <= lat <= 90.0) or not (-180.0 <= lon <= 180.0):
        return None, None
    return lat, lon


def _clean_optional_float(v: Any) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Reports CRUD
# ---------------------------------------------------------------------------
def create_report(
    *,
    original_image_path: str | Path | None = None,
    annotated_image_path: str | Path | None = None,
    detection_category: str | None = None,
    confidence: float | None = None,
    bbox: Iterable[float] | None = None,
    num_detections: int = 0,
    latitude: float | None = None,
    longitude: float | None = None,
    location_source: str = "unknown",
    location_approximate: bool = True,
    review_status: str = config.DEFAULT_REVIEW_STATUS,
    model_name: str | None = None,
    notes: str | None = None,
    timestamp: str | None = None,
    detections: list[dict] | None = None,
    db_path: str | Path | None = None,
) -> int:
    """Insert a report (and any per-object detections). Returns report_id."""
    init_db(db_path)
    if review_status not in REVIEW_STATUSES:
        raise ValueError(f"Invalid review_status '{review_status}'. Allowed: {REVIEW_STATUSES}")
    lat, lon = _validate_lat_lon(latitude, longitude)
    bbox_vals = list(bbox) if bbox is not None else [None, None, None, None]
    while len(bbox_vals) < 4:
        bbox_vals.append(None)
    bbox_vals = [_clean_optional_float(v) for v in bbox_vals[:4]]

    report_uuid = uuid.uuid4().hex
    ts = timestamp or _utc_now_iso()

    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO detection_reports (
                report_uuid, original_image_path, annotated_image_path,
                detection_category, confidence, bbox_x_min, bbox_y_min,
                bbox_x_max, bbox_y_max, num_detections, latitude, longitude,
                location_source, location_approximate, timestamp, review_status,
                model_name, notes
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                report_uuid, _safe_path_str(original_image_path), _safe_path_str(annotated_image_path),
                detection_category, _clean_optional_float(confidence), *bbox_vals,
                int(num_detections), lat, lon, location_source, int(bool(location_approximate)),
                ts, review_status, model_name, notes,
            ),
        )
        report_id = int(cur.lastrowid)

        if detections:
            conn.executemany(
                """
                INSERT INTO detection_results (
                    report_id, damage_category, class_id, confidence,
                    bbox_x_min, bbox_y_min, bbox_x_max, bbox_y_max,
                    bbox_x_center_norm, bbox_y_center_norm, bbox_w_norm, bbox_h_norm
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                [
                    (
                        report_id,
                        str(d.get("class_name") or d.get("damage_category") or "Unknown"),
                        _clean_optional_float(d.get("class_id")),
                        _clean_optional_float(d.get("confidence")),
                        *[_clean_optional_float(v) for v in _bbox4(d)],
                        *[_clean_optional_float(v) for v in _xywhn4(d)],
                    )
                    for d in detections
                ],
            )
    return report_id


def _bbox4(d: dict) -> list:
    b = d.get("bbox") or [d.get("bbox_x_min"), d.get("bbox_y_min"), d.get("bbox_x_max"), d.get("bbox_y_max")]
    b = list(b) + [None] * 4
    return b[:4]


def _xywhn4(d: dict) -> list:
    b = d.get("bbox_xywhn") or [d.get("bbox_x_center_norm"), d.get("bbox_y_center_norm"), d.get("bbox_w_norm"), d.get("bbox_h_norm")]
    b = list(b) + [None] * 4
    return b[:4]


def get_report(report_id: int, db_path: str | Path | None = None) -> dict | None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM detection_reports WHERE report_id = ?", (int(report_id),)).fetchone()
        return dict(row) if row else None


def list_reports(db_path: str | Path | None = None) -> list[dict]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM detection_reports ORDER BY report_id DESC").fetchall()
        return [dict(r) for r in rows]


def list_results_for_report(report_id: int, db_path: str | Path | None = None) -> list[dict]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM detection_results WHERE report_id = ? ORDER BY result_id", (int(report_id),)
        ).fetchall()
        return [dict(r) for r in rows]


def update_report(report_id: int, db_path: str | Path | None = None, **fields) -> bool:
    """Update whitelisted columns on a report. Returns True if a row changed."""
    allowed = {
        "original_image_path", "annotated_image_path", "detection_category", "confidence",
        "bbox_x_min", "bbox_y_min", "bbox_x_max", "bbox_y_max", "num_detections",
        "latitude", "longitude", "location_source", "location_approximate",
        "timestamp", "review_status", "model_name", "notes",
    }
    updates = {k: v for k, v in fields.items() if k in allowed}
    if not updates:
        return False
    if "review_status" in updates and updates["review_status"] not in REVIEW_STATUSES:
        raise ValueError(f"Invalid review_status '{updates['review_status']}'")
    if "latitude" in updates or "longitude" in updates:
        cur = get_report(report_id, db_path) or {}
        lat = updates.get("latitude", cur.get("latitude"))
        lon = updates.get("longitude", cur.get("longitude"))
        lat, lon = _validate_lat_lon(lat, lon)
        updates["latitude"] = lat; updates["longitude"] = lon
    for path_key in ("original_image_path", "annotated_image_path"):
        if path_key in updates:
            updates[path_key] = _safe_path_str(updates[path_key])

    set_clause = ", ".join(f"{k} = ?" for k in updates)
    params = list(updates.values()) + [int(report_id)]
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute(f"UPDATE detection_reports SET {set_clause} WHERE report_id = ?", params)  # noqa: S608 (keys whitelisted)
        return cur.rowcount > 0


def delete_report(report_id: int, db_path: str | Path | None = None) -> bool:
    """Delete a report and its detection results. Returns True if removed."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM detection_reports WHERE report_id = ?", (int(report_id),))
        return cur.rowcount > 0


# ---------------------------------------------------------------------------
# Search / filter
# ---------------------------------------------------------------------------
def search_reports(
    *,
    query: str | None = None,
    damage_type: str | None = None,
    review_status: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    db_path: str | Path | None = None,
) -> list[dict]:
    """Search/filter reports with parameterised SQL."""
    init_db(db_path)
    clauses: list[str] = []
    params: list[Any] = []
    if query:
        clauses.append("(notes LIKE ? OR detection_category LIKE ? OR original_image_path LIKE ? OR CAST(report_id AS TEXT) LIKE ?)")
        like = f"%{query}%"
        params.extend([like, like, like, like])
    if damage_type:
        clauses.append("detection_category = ?")
        params.append(damage_type)
    if review_status:
        clauses.append("review_status = ?")
        params.append(review_status)
    if date_from:
        clauses.append("substr(timestamp,1,10) >= ?")
        params.append(date_from)
    if date_to:
        clauses.append("substr(timestamp,1,10) <= ?")
        params.append(date_to)
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = f"SELECT * FROM detection_reports {where} ORDER BY report_id DESC"  # noqa: S608 (clauses static, values bound)
    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Analytics
# ---------------------------------------------------------------------------
def get_statistics(db_path: str | Path | None = None) -> dict:
    """Real dashboard statistics straight from the database."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        total_reports = conn.execute("SELECT COUNT(*) FROM detection_reports").fetchone()[0]
        total_detections = conn.execute("SELECT COUNT(*) FROM detection_results").fetchone()[0]

        def count_category(name_variants: list[str]) -> int:
            q = "SELECT COUNT(*) FROM detection_results WHERE damage_category = ? COLLATE NOCASE"
            total = 0
            for v in name_variants:
                total += conn.execute(q, (v,)).fetchone()[0]
            return total

        per_class = {}
        for name in config.DAMAGE_CLASSES:
            per_class[name] = conn.execute(
                "SELECT COUNT(*) FROM detection_results WHERE damage_category = ? COLLATE NOCASE", (name,)
            ).fetchone()[0]

        # totals per class from detection_results (ground truth of detections)
        dist_rows = conn.execute(
            "SELECT damage_category AS name, COUNT(*) AS n FROM detection_results GROUP BY damage_category ORDER BY n DESC"
        ).fetchall()
        distribution = {r["name"]: r["n"] for r in dist_rows}

        reports_over_time = [
            dict(r) for r in conn.execute(
                "SELECT substr(timestamp,1,10) AS day, COUNT(*) AS n FROM detection_reports GROUP BY day ORDER BY day"
            ).fetchall()
        ]
        most_reported_locations = [
            dict(r) for r in conn.execute(
                """
                SELECT ROUND(latitude,4) AS latitude, ROUND(longitude,4) AS longitude, COUNT(*) AS n
                FROM detection_reports WHERE latitude IS NOT NULL AND longitude IS NOT NULL
                GROUP BY latitude, longitude ORDER BY n DESC LIMIT 10
                """
            ).fetchall()
        ]
        review_counts = {r["review_status"]: r["n"] for r in conn.execute(
            "SELECT review_status, COUNT(*) AS n FROM detection_reports GROUP BY review_status"
        ).fetchall()}

    return {
        "total_reports": total_reports,
        "total_detections": total_detections,
        "total_potholes": per_class.get("Pothole", 0),
        "total_longitudinal_cracks": per_class.get("Longitudinal Crack", 0),
        "total_transverse_cracks": per_class.get("Transverse Crack", 0),
        "total_alligator_cracks": per_class.get("Alligator Crack", 0),
        "per_class": per_class,
        "distribution": distribution,
        "reports_over_time": reports_over_time,
        "most_reported_locations": most_reported_locations,
        "review_counts": review_counts,
    }


# ---------------------------------------------------------------------------
# Model experiments
# ---------------------------------------------------------------------------
def record_experiment(
    *, name: str, model_type: str | None = None, model_path: str | None = None, dataset: str | None = None,
    precision: float | None = None, recall: float | None = None, f1_score: float | None = None,
    map50: float | None = None, map50_95: float | None = None, inference_time_ms: float | None = None,
    metrics_json: str | None = None, artifacts_dir: str | None = None, db_path: str | Path | None = None,
) -> int:
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO model_experiments (name, model_type, model_path, dataset, precision, recall,
                f1_score, map50, map50_95, inference_time_ms, created_at, metrics_json, artifacts_dir)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (name, model_type, model_path, dataset, _clean_optional_float(precision), _clean_optional_float(recall),
             _clean_optional_float(f1_score), _clean_optional_float(map50), _clean_optional_float(map50_95),
             _clean_optional_float(inference_time_ms), _utc_now_iso(), metrics_json, artifacts_dir),
        )
        return int(cur.lastrowid)


def list_experiments(db_path: str | Path | None = None) -> list[dict]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM model_experiments ORDER BY experiment_id DESC").fetchall()]


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------
REPORT_CSV_FIELDS = [
    "report_id", "report_uuid", "timestamp", "original_image_path", "annotated_image_path",
    "detection_category", "confidence", "bbox_x_min", "bbox_y_min", "bbox_x_max", "bbox_y_max",
    "num_detections", "latitude", "longitude", "location_source", "location_approximate",
    "review_status", "model_name", "notes",
]


def export_reports_csv(reports: list[dict], output_path: str | Path | None = None) -> tuple[str, bytes]:
    """Export reports to CSV. Returns (filename, csv_bytes); also writes file if path given."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=REPORT_CSV_FIELDS, extrasaction="ignore")
    writer.writeheader()
    for r in reports:
        writer.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in REPORT_CSV_FIELDS})
    data = buf.getvalue().encode("utf-8")
    if output_path is not None:
        out = Path(output_path); out.parent.mkdir(parents=True, exist_ok=True); out.write_bytes(data)
    return "roadguard_reports.csv", data
