# RoadGuard AI – Intelligent Road Damage Detection and Reporting System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B)](https://streamlit.io)
[![YOLO11](https://img.shields.io/badge/YOLO11-Ultralytics-00BFFF)](https://github.com/ultralytics/ultralytics)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C)](https://pytorch.org)
[![SQLite](https://img.shields.io/badge/SQLite-database-003B57)](https://sqlite.org)
[![Fedora](https://img.shields.io/badge/Fedora-Linux-294172)](https://fedoraproject.org)

A complete **end-to-end Artificial-Intelligence application** that detects and classifies road damage
from road photographs using **YOLO11 (Ultralytics) + PyTorch**, stores results in **SQLite**, provides
real analytics, and visualises damage locations on an **interactive Folium / OpenStreetMap** map — all in a
**modern dark Streamlit dashboard**.

> **Academic individual Python AI project.** No hardcoded results, no fake statistics, no invented metrics.
> Everything shown comes from **actual YOLO11 inference** and **real database / training artifacts**.
> If no trained model is present, the app starts and clearly says **setup is required**; it never pretends.

---

## Table of contents
- [Features](#features)
- [Technologies](#technologies)
- [System requirements](#system-requirements)
- [Installation (Fedora Linux)](#installation-fedora-linux)
- [Dataset download](#dataset-download)
- [Dataset conversion](#dataset-conversion)
- [Model training](#model-training)
- [Model evaluation](#model-evaluation)
- [Running predictions](#running-predictions)
- [Launching the Streamlit app](#launching-the-streamlit-app)
- [Database design](#database-design)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Nepal-local data + annotation](#nepal-local-data--annotation)
- [Screenshots](#screenshots)
- [Known limitations](#known-limitations)
- [Future improvements](#future-improvements)
- [Documentation](#documentation)

---

## Features
- **Real YOLO11 object detection** of 4 road-damage classes: **D00 Longitudinal Crack, D10 Transverse
  Crack, D20 Alligator Crack, D40 Pothole**; multiple detections per image.
- Upload **JPG/JPEG/PNG**; validation; annotated output with bounding boxes + confidence; **download**
  annotated image; **save report**.
- **Premium dark dashboard**: totals, pothole/crack counts, damage distribution, reports over time,
  per-class stats, most-reported locations, recent reports, model status.
- **Reports Management**: professional table, search, filters (damage type / date / review status), view
  details, **update review status** (Pending / Reviewed / Incorrect Detection / Requires Inspection),
  **delete with confirmation**, **CSV export**.
- **Interactive map**: Folium + OpenStreetMap, per-category marker colours, popups, filters, **only real
  coordinates**, **approximate-manual vs verified-GPS**, manual location entry, no invented coordinates.
- **Model Performance**: model info, status, dataset stats, class distribution, **Precision / Recall /
  mAP@0.50 / mAP@0.50:0.95 / F1**, **confusion matrix**, **training & validation loss curves**, inference
  speed, example predictions, **compare public baseline vs public + Nepal-local fine-tuned** (real results
  only; missing metrics shown as —).
- **SQLite** persistence, CRUD, parameterised SQL, auto table creation, persistence across restarts.
- **Reproducible pipeline**: RDD2022 → Pascal VOC → **YOLO** conversion, leakage-free per-image splits,
  class-balance inspection, **augmentation**, `data.yaml`, statistics + visualisations, GPU/CPU auto.
- **Clear model states**: untrained setup / COCO baseline / trained project model.

---

## Technologies
Python 3.10+ · **Streamlit** · **Ultralytics YOLO11** · **PyTorch** (CPU/CUDA) · **OpenCV** · **Pillow** ·
**SQLite** · **Pandas** · **NumPy** · **Plotly** · **Matplotlib** · **Folium** + **streamlit-folium** +
OpenStreetMap · **scikit-learn** · **pytest** · **lxml** · **PyYAML**.

---

## System requirements
- **Fedora Linux** (also works on other Linux/macOS/Windows)
- **Python 3.10–3.13** (3.12 recommended; this project was built/tested on 3.14; **not** 3.15 for wheels)
- ~4 GB RAM minimum (CPU training needs more); **NVIDIA GPU + CUDA optional** (auto-detected, CPU fallback)
- ~10 GB free disk for datasets + weights; internet for first-time downloads
- `git`, `gcc`, `gcc-c++`, `make`, `cmake`, `libGL`, `glib2` (Fedora packages below)

---

## Installation (Fedora Linux)

### Option A — Conda (recommended; clean Python version)
```bash
# 1. System packages
sudo dnf update -y
sudo dnf install -y git gcc gcc-c++ make cmake libGL glib2 libSM libXext libXrender
sudo dnf install -y python3-pip

# 2. Get the project
git clone <your-repo-url> RoadGuard-AI
cd RoadGuard-AI

# 3. Environment (Python 3.12)
conda create -n roadguard python=3.12 -y
conda activate roadguard
python -m pip install --upgrade pip

# 4. PyTorch — CPU-only Fedora:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
#    …or NVIDIA GPU (CUDA 12.4 example; see https://pytorch.org/get-started/locally/):
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 5. Rest of dependencies
pip install -r requirements.txt
```

### Option B — `venv`
```bash
cd RoadGuard-AI
python3 -m venv .venv
source .venv/bin/activate            # Fedora bash
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # CPU
pip install -r requirements.txt
```

**Activating the virtual environment** (every new terminal):
```bash
conda activate roadguard            # Option A
# or
source .venv/bin/activate           # Option B
```

**Verify:**
```bash
python -c "import torch, ultralytics, cv2, streamlit, folium, pandas, plotly; \
print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); print('ultralytics', ultralytics.__version__)"
```

> **GPU:** if `torch.cuda.is_available()` is `True`, training/inference use GPU `0`; otherwise **CPU**.
> No NVIDIA GPU is required. Apple MPS is used when available.

---

## Dataset download
Primary dataset: **RDD2022 – Road Damage Dataset** (genuine, multi-national; **not Kaggle**).

- **Official repo:** https://github.com/sekilab/RoadDamageDetector
- **Figshare (RDD2022, CRDDC'2022):**
  https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547
- **Challenge data info:** https://orddc2024.sekilab.global/data/

```bash
mkdir -p data/raw
# Download RDD2022_released_through_CRDDC2022.zip (or a country-specific zip) from Figshare, then:
cd data/raw
unzip RDD2022_released_through_CRDDC2022.zip -d RDD2022
cd ../..
# (S3 mirrors listed in the upstream README may also work; Figshare is the official source.)
```

**Verified in this submission:** the outer archive is **13,264,172,619 bytes**, MD5
**`b62bd51d2ffcfaa76c60f234f0cc2bb3`**, and passes `unzip -t` with no errors. It stores each country as
a nested zip; India's archive is 526,709,145 bytes and contains **7,706 annotated train images** and
**1,959 unlabelled test images**.

**Inspect structure:** each country has `train/images`, `train/annotations/xmls`, `test/images`.
Annotations are **Pascal VOC XML**. Source classes include `D00,D10,D20,D40` (+ others); **we keep the
four target classes**. See `docs/dataset_documentation.md` for the verified India statistics and the
documented 2,000-image subset (1,400 / 300 / 300, zero leakage).

**Large / private datasets are NOT committed to GitHub** (`.gitignore` excludes `data/raw`,
`data/local_images`, `data/annotations`, `data/splits`, `*.pt`, `models/`, `outputs/`).

---

## Dataset conversion
Convert Pascal VOC → **YOLO**, split per-image (**no data leakage**), emit `data.yaml`, stats + charts:

```bash
# Full annotated tree (GPU/large-data path):
python convert_dataset.py --raw data/raw/RDD2022 --out data/splits
# CPU-friendly 2,000-image India subset used for the reported checkpoint:
python convert_dataset.py --raw data/raw/RDD2022 --out data/splits --max-images 2000
# Optional split/augmentation overrides:
python convert_dataset.py --raw data/raw/RDD2022 --out data/splits \
    --train-ratio 0.7 --val-ratio 0.15 --test-ratio 0.15 --seed 42 --augment-train
```

`--max-images N` selects a deterministic, **rare-class-aware** stratified subset (images containing the
rarest class are chosen first). This is the recommended path for CPU-only machines; it is recorded in
`dataset_stats.json` (`max_images`, `parsed_images_before_sampling`) so the training scale is never hidden.

Verify the generated dataset (labels, ranges, corruption, and train/val/test leakage):

```bash
python scripts/verify_dataset.py --data data/splits
```

**One-command CPU workflow** (extract India → subset → verify → train → evaluate):

```bash
scripts/prepare_cpu_subset.sh India 2000   # extract nested country zip + convert + verify
scripts/train_cpu_subset.sh                # 30-epoch CPU training + test evaluation + DB record
```

Outputs in `data/splits/`: `train|val|test/images`, `train|val|test/labels`, `data.yaml`,
`dataset_stats.json`, and charts in `outputs/dataset_stats/`. **Class imbalance** can be inspected from
`dataset_stats.json`. **Augmentation** is applied during training (Ultralytics built-ins) and optionally
materialised copies. See `docs/dataset_documentation.md`.

---

## Model training
Starts from pretrained **YOLO11n** (`yolo11n.pt`, cached in `models/pretrained/`), trains on prepared data,
saves checkpoints, **best → `models/trained/best.pt`**, `last.pt`, `results.csv`, and records
`outputs/evaluations/training_results.json`. **GPU auto, CPU fallback.** Configurable epochs / image size /
batch size / learning rate.

```bash
python train.py --data data/splits/data.yaml --epochs 100 --imgsz 640 --batch 16 --lr 0.01
# CPU quick test:
python train.py --data data/splits/data.yaml --epochs 10 --imgsz 416 --batch 8 --device cpu
# GPU:
python train.py --data data/splits/data.yaml --epochs 100 --device 0
# fine-tune from a previous checkpoint:
python train.py --data data/splits/data.yaml --base-model models/trained/best.pt --epochs 50
```

A reproducible notebook is at `notebooks/model_training.ipynb`.

> **Honesty:** a model is **not** called "trained" unless training actually ran. With no `best.pt`, inference
> uses a **clearly-labelled COCO baseline**, never fake predictions. This checkpoint's actual training scale
> and measured metrics are recorded in `docs/model_documentation.md` +
> `outputs/evaluations/`.

---

## Model evaluation
Real Ultralytics validation on a real split; nothing invented; missing metrics reported as —.

```bash
python evaluate.py --model models/trained/best.pt --split test --name model_eval --record
```
Produces `outputs/evaluations/model_eval/evaluation_metrics.json`, **confusion matrix**, PR curves,
training/validation loss curves (`export_training_curves` from `results.csv`). Reports **Precision, Recall,
mAP@0.50, mAP@0.50:0.95, F1, per-class, inference time**. See the **Model Performance** page.

---

## Running predictions
```bash
python predict.py path/to/road.jpg                 # uses trained best.pt, else labelled COCO baseline
python predict.py road.png --conf 0.3 --device cpu --out outputs/annotated_images/road.png
```
Prints damage class, class id, confidence, bounding box, **count**, inference time; saves **annotated**
image; **original unchanged**. Actual **YOLO11 inference** (no hardcoded results).

In Python:
```python
from src.detection import RoadDamageDetector
det = RoadDamageDetector(confidence=0.25)          # trained best.pt or clearly-labelled baseline
res = det.predict_file("road.jpg", save_annotated_to="outputs/annotated_images/road.png")
print(res.num_detections, [d.to_dict() for d in res.detections], res.inference_time_ms)
```

---

## Launching the Streamlit app
```bash
streamlit run app.py
```
Then open http://localhost:8501.

**Six pages** (sidebar): **Dashboard** · **Detect Road Damage** · **Reports Management** ·
**Interactive Damage Map** · **Model Performance** · **About / Documentation**.

**The app starts even without a trained model**, showing a clear *"setup required / no best.pt"* message and
(on detection) a labelled COCO baseline. **No fake AI output.**

---

## Database design
SQLite file `database/roadguard.db`, auto-created. Parameterised SQL; CRUD; safe relative image refs.
- `detection_reports` — one row per report: report id + uuid, original/annotated image paths, primary
  category/confidence/bbox, count, lat/long, location source + approximate flag, timestamp, review status,
  model name, notes.
- `detection_results` — one row per detected object (FK `report_id` ON DELETE CASCADE): category, class id,
  confidence, pixel bbox, normalised xywh.
- `model_experiments` — optional evaluation tracking.
See `docs/project_documentation.md`. CSV export available.

---

## Project structure
```
RoadGuard-AI/
├── app.py                     # Streamlit entry (st.navigation, theme, DB init)
├── config.py                  # all reusable settings/paths/classes
├── train.py  predict.py  evaluate.py  convert_dataset.py
├── requirements.txt  .gitignore  README.md
├── .streamlit/config.toml     # dark theme
├── src/                       # preprocessing, dataset_converter, detection, training, evaluation, database, mapping, ui, utils
├── pages/                     # 1_Dashboard … 6_About
├── data/{raw,processed,local_images,annotations,splits}
├── models/{pretrained,trained}  # best.pt / last.pt / runs/roadguard_india_2000
├── outputs/{predictions,annotated_images,reports,evaluations,dataset_stats}
├── database/roadguard.db
├── docs/                      # installation, architecture, dataset, preprocessing,
│                              # training, evaluation, database, testing, user guide,
│                              # model, limitations, Nepal guide, screenshots/
├── scripts/                   # download, prepare subset, verify dataset, train+evaluate
├── notebooks/model_training.ipynb
└── tests/                     # pytest unit + integration + Streamlit AppTest
```

---

## Testing
```bash
pytest -q                       # full suite
pytest tests/test_database.py -q
pytest tests/test_detection.py -q
```
Covers image uploads/validation, invalid formats, preprocessing, **real AI prediction**, multiple detections,
no-damage images, DB insert/retrieve/update/delete, CSV export, missing model/dataset files, map rendering
with missing coordinates, **application startup**, and every Streamlit page (AppTest). See
`docs/testing_documentation.md`.

---

## Nepal-local data + annotation
Collect **original** road photos in **Itahari & nearby Nepal areas** (safe, consent-respecting; **never
fabricate images or annotations**), annotate the four classes with **CVAT** or **Label Studio** (Pascal VOC),
convert, and **fine-tune**; record a **separate experiment** to compare **public baseline vs public +
Nepal-local**. Full procedure: `docs/data_collection_nepal.md`. Local data stays **outside GitHub**.

---

## Screenshots
Add your own evidence screenshots to `docs/screenshots/` (dashboard, detection, reports, map, model
performance, training curves, confusion matrix, dataset stats, annotated predictions). See
`docs/screenshots/README.md`. *(Screenshots require a running app + trained model; none are faked.)*

---

## Known limitations
- The reported checkpoint is trained **honestly on a 2,000-image India subset** of RDD2022 (1,400 train /
  300 val / 300 test) for **30 epochs at 416 px on CPU** — **not** on the full 38,385-image multi-country
  training set. **Full accuracy needs GPU + full data** (commands above).
- D10 Transverse Crack is genuinely rare (68 boxes / 60 images in India); per-class D10 metrics are noisy.
- A COCO baseline is **not** road-damage trained; accuracy depends on training data + image conditions.
- SQLite single-file; concurrent multi-user production would need a server DB.
- Location only where **real** coordinates provided; approximate-manual vs verified-GPS clearly marked.
- **Nepal-local** model requires your own collected + annotated data; no local dataset is shipped.
- See `docs/limitations_and_future_work.md` for the complete, honest list.

---

## Future improvements
Full GPU training; baseline-vs-Nepal comparison; ONNX/OpenVINO export; video/streaming; GPS (consented);
map clustering; auth/roles; active learning from "Incorrect Detection"; severity scoring; PDF reports.

---

## Documentation
- `docs/installation_guide.md` — verified environment, Fedora/PyTorch install, run + troubleshoot
- `docs/architecture.md` — modules, request flow, model lifecycle, data model
- `docs/project_documentation.md` — condensed AI pipeline + Fedora notes
- `docs/dataset_documentation.md` — RDD2022 checksums, India counts, 2,000-image subset, verification + stats
- `docs/preprocessing_documentation.md` — validation, colour handling, letterbox, VOC→YOLO math
- `docs/training_guide.md` — exact CPU command, configuration, checkpoints, honest scope
- `docs/evaluation_documentation.md` — metrics, thresholds, artifacts, per-class results
- `docs/database_documentation.md` — schema, indexes, CRUD, integrity rules, persistence
- `docs/testing_documentation.md` — test strategy, isolation, how to run
- `docs/user_guide.md` — every page and end-to-end workflow
- `docs/limitations_and_future_work.md` — dataset/model/app limitations + future work
- `docs/model_documentation.md` — model, training config, **real measured metrics**
- `docs/data_collection_nepal.md` — Itahari collection + CVAT/Label Studio annotation guide
