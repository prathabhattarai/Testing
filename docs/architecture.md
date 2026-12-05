# System Architecture

## High-level view

```
                    ┌────────────────────────────────────────────┐
                    │            Streamlit UI (app.py)           │
                    │  Dashboard · Detect · Reports · Map ·      │
                    │  Model Performance · About                  │
                    └───────────────┬────────────────────────────┘
                                    │ calls
        ┌───────────────────────────┼─────────────────────────────┐
        │                           │                             │
        ▼                           ▼                             ▼
┌───────────────┐          ┌────────────────┐           ┌─────────────────┐
│ Detection     │          │ Persistence    │           │ Evaluation /    │
│ src/detection │          │ src/database   │           │ training        │
│ YOLO11 + CV   │          │ SQLite CRUD    │           │ Ultralytics     │
└───────┬───────┘          └───────┬────────┘           └────────┬────────┘
        │                          │                             │
        ▼                          ▼                             ▼
  OpenCV/Pillow            database/roadguard.db        data/splits + models
  validation, boxes,       detection_reports             best.pt / last.pt
  annotated images         detection_results             results.csv / eval JSON
                           model_experiments
```

## Main modules

| Module | Responsibility |
|---|---|
| `config.py` | Single source of truth for paths, class map, thresholds, split ratios |
| `src/preprocessing.py` | Image validation, RGB/alpha handling, letterbox, box drawing, safe saving |
| `src/detection.py` | `RoadDamageDetector`; model resolution (trained `best.pt` → labelled COCO baseline), inference, structured `Detection`/`PredictionResult` |
| `src/dataset_converter.py` | Safe Pascal VOC parsing, 4-class mapping, YOLO conversion, rare-class-aware subset, leakage-free splits, stats/charts |
| `src/training.py` | YOLO11n fine-tuning, device selection, checkpoint copies, training record JSON |
| `src/evaluation.py` | Ultralytics validation, real metric extraction, confusion matrix, loss curves; evaluation confidence fixed at 0.001 for full PR curves |
| `src/database.py` | SQLite schema, parameterised CRUD, search/filter, analytics, CSV, experiment records |
| `src/mapping.py` | Folium map construction, category colours, real-coordinate filtering |
| `src/ui.py` | Theme, hero, metric cards, badges |
| `scripts/*.sh` | Download, extract + subset, CPU train + evaluate workflow |

## Request flow: image → detection → report

1. Streamlit validates the upload (extension, size, decodability, minimum dimensions).
2. The original bytes are written unchanged to `data/processed/uploads/`.
3. `RoadDamageDetector.predict_uploaded_bytes()` runs actual YOLO11 inference.
4. Every predicted box is converted to pixel `bbox` + normalised `bbox_xywhn`.
5. An annotated copy is saved under `outputs/annotated_images/`; the original is untouched.
6. The result is held in `st.session_state` so it survives Streamlit reruns.
7. Saving writes one `detection_reports` row plus one `detection_results` row per box.
8. Reports/Dashboard/Map read those rows; no statistics are hardcoded.

## Model lifecycle

```
yolo11n.pt (COCO)
      │ transfer learning
      ▼
models/trained/runs/<run>/weights/{best,last}.pt
      │ copied by src/training.py
      ▼
models/trained/best.pt  ──►  src/detection.py (preferred at runtime)
      │
      ▼
evaluate.py ──► outputs/evaluations/model_eval/evaluation_metrics.json
                confusion_matrix.png · PR curves · training_curves/
```

If `best.pt` is absent, detection falls back to the COCO baseline **only for
inspection**; report saving is disabled so baseline output cannot pollute the
road-damage database.

## Data model

- `detection_reports` – one report (image) with primary category, confidence,
  pixel bbox, count, optional real coordinates, review status, model name.
- `detection_results` – one row per detected object, FK to report with
  `ON DELETE CASCADE`.
- `model_experiments` – recorded real evaluation metrics for comparison.

Indexes exist on status, category, timestamp, report FK, and detection category.
All user values are bound parameters; only whitelisted column names are
interpolated in `update_report`.

## Configuration and deployment

- All paths are relative to the project root (`pathlib`), so the app is portable.
- Runtime directories are created by `config.ensure_directories()`.
- SQLite is a single file and is suitable for a single-user academic demo, not
  concurrent multi-user production.
- CPU/GPU selection is automatic (`torch.cuda` → GPU, else CPU); the verified
  submission ran entirely on CPU.
