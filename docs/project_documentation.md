# RoadGuard AI — Project Documentation

## Overview
RoadGuard AI is an end-to-end computer-vision application for **road-damage detection & reporting**.
It runs real **YOLO11** inference, persists results in **SQLite**, and exposes a **Streamlit** dashboard.

## Architecture
```
Streamlit pages (app.py + pages/*)
        │
        ▼
src/ modules ─────────────────────────────────────────────┐
  preprocessing      image load/validate/resize/annotate   │
  dataset_converter  Pascal VOC XML -> YOLO + splits       │
  training           YOLO11n training, checkpoints, logs   │
  detection          prediction pipeline (reusable)        │
  evaluation         metrics, confusion matrix, curves     │
  database           SQLite CRUD + analytics + CSV         │
  mapping            Folium/OpenStreetMap builder          │
  ui                 premium dark theme + components       │
  utils              logging, safe JSON, paths             │
        │                                                 │
        ▼                                                 ▼
Ultralytics YOLO11 + PyTorch (CPU/GPU)            SQLite (database/roadguard.db)
```

## AI pipeline (simple explanation)
1. **Collect** real road images (+ optional location). Originals are never modified.
2. **Annotate** damage (`D00`,`D10`,`D20`,`D40`) as Pascal VOC boxes.
3. **Convert** VOC → YOLO; **split per image** (train/val/test, seed) to **prevent data leakage**.
4. **Train** YOLO11n from COCO-pretrained `yolo11n.pt`; **augment**; GPU or CPU; save `best.pt`.
5. **Evaluate** on the test split → real Precision/Recall/mAP/F1/confusion matrix/loss curves.
6. **Predict**: upload image → validate → real inference → structured detections + annotated image.
7. **Report**: save to SQLite with optional location + review status; analytics + map read from DB.

## Model states (honest)
- **Untrained setup:** no `models/trained/best.pt`; app starts; clear message.
- **Baseline:** COCO-pretrained YOLO11n; **not** road-damage trained; clearly labelled.
- **Trained project model:** `models/trained/best.pt`; metrics from real evaluation.

## Database design
See README + `docs/`. Tables `detection_reports`, `detection_results`, `model_experiments`.
Parameterised queries; FK cascade; invalid coordinates → NULL (never invented); review-status whitelist;
safe relative image paths; persistence across restarts; CSV export.

## Fedora Linux notes
- Use a **venv/conda**; **Python 3.10–3.13** (3.12 recommended); not 3.15 for ML wheels.
- `sudo dnf install -y gcc gcc-c++ make cmake libGL glib2 libSM libXext libXrender`
- CPU PyTorch: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`
- GPU: match CUDA build per https://pytorch.org/get-started/locally/ ; app falls back to CPU.
- Run `streamlit run app.py`. No secrets in source; `.env` gitignored.

## Configuration
All reusable settings in `config.py`. `.streamlit/config.toml` dark theme. No absolute paths.
