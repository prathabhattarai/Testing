# Training Guide

## Hardware actually used

| Resource | Value |
|---|---|
| CPU | AMD Ryzen 5 7520U (4 cores / 8 threads) |
| RAM | 14 GB |
| GPU | None (CPU-only PyTorch 2.15.0+cpu) |
| Disk | ~345 GB free during the run |

A 1-epoch benchmark on 15% of the training split (210 images) at 416 px took
**~4 minutes wall time** including validation. Full training was therefore
planned as 30 epochs on 1,400 images at 416 px (~5–6 min/epoch).

## 1. Prepare data

```bash
# Full verified archive is required (13,264,172,619 bytes, MD5 b62bd51...).
python convert_dataset.py --raw data/raw/RDD2022 --out data/splits --max-images 2000
```

This produces 1,400 train / 300 val / 300 test images. See
`docs/dataset_documentation.md` for the verified counts.

## 2. Train

```bash
python train.py \
  --data data/splits/data.yaml \
  --epochs 30 \
  --imgsz 416 \
  --batch 16 \
  --workers 2 \
  --device cpu \
  --name roadguard_cpu_subset
```

Or use the convenience script:

```bash
scripts/train_cpu_subset.sh
# override: EPOCHS=30 IMGSZ=416 BATCH=16 NAME=roadguard_cpu_subset scripts/train_cpu_subset.sh
```

### Configuration used

| Setting | Value |
|---|---|
| Base model | `yolo11n.pt` (COCO-pretrained, cached in `models/pretrained/`) |
| Epochs | 30 |
| Image size | 416 |
| Batch | 16 |
| Workers | 0–2 (Ultralytics selected 0 on this CPU) |
| Device | CPU |
| Optimizer | Auto (AdamW selected by Ultralytics; lr ≈ 0.00125) |
| Patience | 30 |
| Seed | 42 |
| Augmentation | Ultralytics defaults: mosaic 1.0, fliplr 0.5, hsv_h 0.015, hsv_s 0.7, hsv_v 0.4, translate 0.1, scale 0.5 |

The CLI exposes epochs, image size, batch, learning rate, workers, device,
project, name, patience, seed, and the augmentation knobs
(`src/training.py::TrainingConfig`).

## 3. Outputs

| Artifact | Location |
|---|---|
| Best weights | `models/trained/best.pt` |
| Last weights | `models/trained/last.pt` |
| Run checkpoints | `models/trained/runs/roadguard_cpu_subset/weights/` |
| Per-epoch CSV | `models/trained/runs/roadguard_cpu_subset/results.csv` |
| Training record | `outputs/evaluations/training_results.json` |
| Ultralytics plots | `models/trained/runs/roadguard_cpu_subset/` |
| Live log | `outputs/training_cpu_subset.log` |

Training logs are written with `PYTHONUNBUFFERED=1`; the exact run command and
environment are recorded in this guide and in the training JSON.

## 4. Evaluate

```bash
python evaluate.py \
  --model models/trained/best.pt \
  --data data/splits/data.yaml \
  --split test \
  --imgsz 416 \
  --name model_eval \
  --record \
  --results-csv models/trained/runs/roadguard_cpu_subset/results.csv
```

`--conf` defaults to **0.001** for validation so the full precision–recall curve is
used. Do not use the deployment threshold (0.25) for mAP computation.

## 5. Verify the trained model

```python
from ultralytics import YOLO
m = YOLO("models/trained/best.pt")
print(m.names)          # exactly the four road-damage classes
print(m.task, m.model.nc)
```

Expected: `task='detect'`, `nc=4`, names `{0: 'Longitudinal Crack',
1: 'Transverse Crack', 2: 'Alligator Crack', 3: 'Pothole'}`.

## 6. Honest scope statement

This model is trained on a **2,000-image India subset** of RDD2022 for 30 epochs
on **CPU**, not on the full 38,385-image multi-country training set. This is
adequate for the academic demonstration but is **not** production accuracy.
Reported metrics refer only to this exact checkpoint and split.
