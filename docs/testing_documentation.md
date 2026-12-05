# Testing Documentation

Tests use **pytest**. Run from project root with the venv active.

```bash
pytest -q
pytest tests/ -q
pytest tests/test_database.py -q
pytest tests/test_preprocessing.py -q
pytest tests/test_detection.py -q
pytest tests/test_dataset_converter.py -q
pytest tests/test_mapping.py -q
pytest tests/test_streamlit_app.py -q
pytest tests/test_app_startup.py -q
pytest --cov=src --cov-report=term-missing -q
```

## What is covered
**Image processing** (`test_preprocessing.py`): valid image OK; missing file; bad extension; corrupt/empty;
too-small; uploaded-bytes validation; RGB order; resize; letterbox; grayscale + RGBA→RGB; draw + save
annotated; **original unchanged**.

**Dataset conversion** (`test_dataset_converter.py`): VOC→YOLO math; all four label mappings; skip
non-target + degenerate; leakage-free per-image split; `data.yaml`; stats recompute; missing raw root;
filter when no target boxes.

**Detection** (`test_detection.py`): model status; **missing model file** raises; strict no-baseline raises;
**real YOLO inference** structure; class id/name; confidence in [0,1]; bbox len 4; count consistency;
annotated shape; inference time ≥0; **no-damage image → 0 allowed (never fabricated)**; invalid file;
uploaded bytes; original unchanged. *(Skips gracefully if weights can't be obtained offline.)*

**Database** (`test_database.py`): table creation; insert + retrieve; **multiple detections per report**;
invalid coordinates → NULL; missing values; **invalid review status rejected**; update + cascade delete;
search/filter; statistics; **CSV export** round-trip; experiments; **persistence across connections**.

**Map** (`test_mapping.py`): valid coords; **missing/None/invalid/out-of-range**; empty; mixed; OSM render.

**Application startup** (`test_app_startup.py`, `test_streamlit_app.py`): `app.py` + all pages compile;
all `src` modules compile; DB init; `config.ensure_directories`; **every Streamlit page renders without
exception** (Streamlit `AppTest`).

## Missing model / dataset
`RoadDamageDetector` raises `ModelNotAvailableError`; strict mode disallows baseline; evaluation raises
`FileNotFoundError`; converter raises `FileNotFoundError`. The Streamlit app **starts** and shows clear
messages when `best.pt` or `data.yaml` is absent. **No fake output.**

## Notes
- DB tests use `tmp_path` SQLite; no project DB pollution.
- Detection tests use real YOLO11n; first run may download `yolo11n.pt` (cached in `models/pretrained/`).
- Run full suite before declaring completion.
