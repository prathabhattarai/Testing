# Database Documentation

Storage: **SQLite** file `database/roadguard.db` (auto-created by `init_db()`).
All queries use bound parameters; no user value is interpolated into SQL.

## Schema

### `detection_reports`

One row per saved road image / report.

| Column | Type | Meaning |
|---|---|---|
| `report_id` | INTEGER PK | Auto-increment ID |
| `report_uuid` | TEXT UNIQUE | Internal UUID |
| `original_image_path` | TEXT | Relative path to untouched upload |
| `annotated_image_path` | TEXT | Relative path to annotated output |
| `detection_category` | TEXT | Primary (highest-confidence) category, or `No damage` |
| `confidence` | REAL | Primary confidence (nullable) |
| `bbox_x_min/y_min/x_max/y_max` | REAL | Primary pixel bbox (nullable) |
| `num_detections` | INTEGER | Total detected objects |
| `latitude`, `longitude` | REAL | Only real provided values; invalid values become NULL |
| `location_source` | TEXT | `unknown`, `manual`, or `gps` |
| `location_approximate` | INTEGER | 1 when not verified GPS |
| `timestamp` | TEXT | UTC ISO-8601 |
| `review_status` | TEXT | Pending / Reviewed / Incorrect Detection / Requires Inspection |
| `model_name` | TEXT | Weights actually used |
| `notes` | TEXT | Optional user notes |

### `detection_results`

One row per detected object (multiple detections per report).

| Column | Type | Meaning |
|---|---|---|
| `result_id` | INTEGER PK | Auto-increment |
| `report_id` | INTEGER FK | `detection_reports(report_id) ON DELETE CASCADE` |
| `damage_category` | TEXT | Class name |
| `class_id` | INTEGER | 0–3 |
| `confidence` | REAL | Per-object confidence |
| `bbox_x_min/y_min/x_max/y_max` | REAL | Pixel coordinates |
| `bbox_x_center_norm` | REAL | Normalised x centre |
| `bbox_y_center_norm` | REAL | Normalised y centre |
| `bbox_w_norm`, `bbox_h_norm` | REAL | Normalised width/height |

### `model_experiments`

Records real evaluation runs for comparison: name, model type/path, dataset,
precision, recall, F1, mAP@0.50, mAP@0.50:0.95, inference ms, created_at,
metrics JSON, artifacts directory.

## Indexes

- `review_status`, `detection_category`, `timestamp` on reports.
- `report_id`, `damage_category` on results.

## Operations (`src/database.py`)

| Function | Purpose |
|---|---|
| `init_db()` | Create tables/indexes (idempotent) |
| `create_report(...)` | Insert report + per-object detections atomically |
| `get_report(id)` / `list_reports()` | Read |
| `list_results_for_report(id)` | Per-object boxes |
| `update_report(id, **fields)` | Whitelisted update; validates review status and lat/lon |
| `delete_report(id)` | Delete report; cascade removes its detections |
| `search_reports(query, damage_type, review_status, date_from, date_to)` | Parameterised filters |
| `get_statistics()` | Dashboard totals, per-class counts, time series, locations, review counts |
| `record_experiment(...)` / `list_experiments()` | Evaluation tracking |
| `export_reports_csv(reports)` | Downloadable CSV of the filtered report summary |

## Integrity rules

- Invalid latitude/longitude pairs are stored as **NULL**, never invented.
- Invalid `review_status` raises `ValueError`.
- Image references are stored relative to the project root where possible.
- Foreign keys are enabled on every connection (`PRAGMA foreign_keys = ON`).
- Tests use temporary SQLite files; they never modify the project database.

## Persistence

Reports survive application restarts because SQLite writes to disk immediately
and the app re-opens the same `database/roadguard.db`. This is verified by
`tests/test_database.py::test_persistence_across_connections` and by the final
live walkthrough (report saved, server restarted, report still present).
