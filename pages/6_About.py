"""Page 6 — About / Documentation."""

from __future__ import annotations

import streamlit as st

import config
from src.ui import apply_theme, hero

apply_theme()

hero("About / Documentation", f"{config.APP_NAME} v{config.APP_VERSION}", icon="info")

st.markdown(f"""
## Project introduction
**{config.APP_NAME}** is an end-to-end Artificial-Intelligence application for detecting and classifying
road-surface damage from road photographs, saving reports, and visualising where damage occurs.

**Problem statement.** Road networks degrade through cracks and potholes. Manual inspection is slow,
expensive, and inconsistent. Automated, location-aware damage detection helps prioritise maintenance.

**Objectives.**
- Detect & classify **four** road-damage types with a real computer-vision model.
- Provide reproducible dataset preparation, training, and evaluation.
- Persist reports in SQLite with review workflow.
- Visualise damage geographically on an interactive map.
- Show **honest** model metrics (never invented).
""")

st.markdown("""
## Technology stack
- **Python 3.10+**, **Streamlit** frontend
- **YOLO11 (Ultralytics)** object detection on **PyTorch** (CPU or CUDA GPU)
- **OpenCV** + **Pillow** image processing
- **SQLite** database (`sqlite3`, parameterised SQL, CRUD)
- **Pandas / NumPy** data analysis, **Plotly / Matplotlib** charts
- **Folium + OpenStreetMap** interactive map
- **pytest** testing
""")

st.markdown("""
## AI model explanation
- Architecture: **YOLO11 nano (`yolo11n.pt`)**, pretrained on COCO, fine-tuned on road-damage data.
- One-stage detector: predicts bounding boxes + class + confidence in a single pass; supports **multiple
  detections per image**.
- Output per detection: **damage class, class ID, confidence, bounding box**; plus **count**, **annotated
  image**, **inference time**.
- **Trained vs baseline vs untrained** are clearly distinguished. With no `models/trained/best.pt`, inference
  uses a clearly-labelled **COCO baseline**, never fake results; the app starts with a clear "setup required" message.
""")

st.markdown("""
## Dataset information
- Primary dataset: **RDD2022 – Road Damage Dataset** (multi-national), official repo
  <https://github.com/sekilab/RoadDamageDetector>, Figshare release *RDD2022 … CRDDC 2022*.
- Source classes include **D00, D10, D20, D40** (+ others); we keep the **four** target classes:
  **D00 Longitudinal Crack, D10 Transverse Crack, D20 Alligator Crack, D40 Pothole**.
- **Pascal VOC XML** annotations are converted to **YOLO** format; per-image train/val/test split with fixed
  seed **prevents data leakage**; class imbalance can be inspected from generated statistics; augmentation is
  applied (Ultralytics built-ins + optional materialised copies).
- **Nepal local data:** original road images collected in **Itahari and nearby areas** (no fabricated photos),
  annotated with **CVAT** or **Label Studio**, then converted and used to **fine-tune** the public model.
  See `docs/dataset_documentation.md`. Large/private datasets are **not** committed to GitHub.
""")

st.markdown("""
## How the application works
1. Upload a road image (JPG/JPEG/PNG, validated).
2. Original is saved unchanged; a processed copy is separate.
3. Real **YOLO11 inference** runs; detections + annotated image returned.
4. Optionally save a **report** (with optional manual/GPS location — **nothing invented**) to **SQLite**.
5. **Dashboard**, **Reports**, **Map**, and **Model Performance** read from the database and saved artifacts.
""")

st.markdown("""
## Limitations
- Accuracy depends on training data; a model trained on a small CPU subset is **not** production-grade.
- COCO baseline ≠ road-damage model; do not rely on baseline outputs.
- Location is only shown when real coordinates are provided; **approximate manual** vs **verified GPS** is marked.
- Weather, image quality, angle, and lighting affect detection.
- SQLite is single-file; concurrent multi-user production would need a server DB.
""")

st.markdown("""
## Future improvements
- Full RDD2022 + Nepal-local training on GPU; model comparison baseline vs fine-tuned with real metrics.
- ONNX/OpenVINO export; mobile deployment; streaming/video damage detection.
- User auth, roles, and audit logs; automatic GPS extraction (with consent); map clustering.
- Active-learning loop for "Incorrect Detection" feedback; alerting for high-severity potholes.
""")
