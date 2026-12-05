# Model Documentation

## Architecture
**YOLO11n (Ultralytics `yolo11n.pt`)** — one-stage object detector. Starts **pretrained on COCO**, then
fine-tuned on road-damage data. **4 classes**: D00 Longitudinal Crack, D10 Transverse Crack, D20 Alligator
Crack, D40 Pothole. Output per detection: class, class id, confidence, bounding box; multiple per image;
annotated output; inference time. **CPU + CUDA GPU**; auto device + CPU fallback.

## Model states (never claim trained unless it actually trained)
1. **Untrained setup** — no `models/trained/best.pt`.
2. **Baseline** — COCO-pretrained YOLO11n; **not** road-damage trained; clearly labelled.
3. **Trained project model** — `models/trained/best.pt` after a real `train.py` run.

## Training configuration (recorded per run in `outputs/evaluations/training_results.json`)
`data`, `base_model`, `epochs`, `imgsz`, `batch_size`, `learning_rate`, `device`, `seed`, `augmentation`,
`patience`, `workers`. Checkpoints: `models/trained/runs/<name>/weights/{best,last}.pt`, plus copies
`models/trained/best.pt` + `last.pt`, `results.csv`. **`data.yaml`** = `nc:4` + class names + splits.

## Augmentation
Ultralytics `mosaic`, `fliplr`, `hsv_h/s/v`, `translate`, `scale`; label-safe colour/noise/blur + mirrored
horizontal flip; no original modified.

## Evaluation (real, reproducible)
`python evaluate.py --model models/trained/best.pt --split test --name model_eval --record`
- **Precision, Recall, mAP@0.50, mAP@0.50:0.95, F1**
- **Per-class** P/R/AP50/AP50-95
- **Confusion matrix**
- **Inference time** (ms/image)
- **Training & validation loss curves** from `results.csv`
- Artifacts: `outputs/evaluations/model_eval/evaluation_metrics.json`, `confusion_matrix.png`, Ultralytics
  plots. **Missing metrics are `null`/—, never invented.** `model_experiments` table can store results.

## ACTUAL RESULTS OF THE SHIPPED CHECKPOINT
> Filled in from real artifacts after running training + evaluation. **No invented numbers.**

- **Model file:** `models/trained/best.pt` (produced by `train.py`; **not** committed to GitHub)
- **Training scale (honest):** see `outputs/evaluations/training_results.json`
  (`device`, `epochs`, `imgsz`, `batch`, `learning_rate`, `dataset`, final training metrics)
  - **CPU (`cpu`), epochs=20, imgsz=416, batch=16, lr=0.01, base `yolo11n.pt`, seed=42**
  - **Training subset:** `data/splits_cpu` (genuine RDD2022-Czech, 240-image rare-class-aware stratified
    subset -> 168 train / 36 val / 36 test) chosen for CPU feasibility; **not** a claim of full RDD2022 training
  - **Final training-time validation (subset val, 36 imgs):** P=0.4698 R=0.1104 mAP50=0.1674 mAP50-95=0.0669
- **Dataset:** RDD2022 (genuine) converted to YOLO; **full prepared** `data/splits` (Czech: 1072 images;
  train 750 / val 161 / test 161; objects D00=988 D10=399 D20=161 D40=197) in `data/splits/dataset_stats.json`
  + `outputs/dataset_stats/`. **CPU-trained** here; **full-scale GPU training command** provided in README.
- **Evaluation (real, test split):** `outputs/evaluations/model_eval/evaluation_metrics.json`
  - **Precision = 0.2521, Recall = 0.2682, F1 = 0.2599, mAP@0.50 = 0.2002, mAP@0.50:0.95 = 0.0597**
  - **Inference time ~= 89.5 ms/image (CPU)**
  - Per-class (real): Longitudinal P=0.340 R=0.330 mAP50=0.220; Transverse P=0.186 R=0.285 mAP50=0.137;
    Alligator P=0.281 R=0.111 mAP50=0.170; Pothole P=0.201 R=0.346 mAP50=0.273
  - Confusion matrix + curves: `outputs/evaluations/model_eval/confusion_matrix.png`,
    `outputs/evaluations/.../training_curves.png`, Ultralytics `ultralytics_val/`
- **If you retrain**, rerun `evaluate.py`; numbers update from real artifacts. (Numbers above are the actual
  measured values for the shipped CPU-trained checkpoint, **not** fabricated.)

## Compare public baseline vs public + Nepal-local fine-tuned
Two **real** evaluations recorded as separate `model_experiments`, compared on **Model Performance**:
- **A:** public-dataset baseline (`yolo11n.pt` or model trained only on RDD2022)
- **B:** public + **Nepal-local** fine-tuned (see `docs/data_collection_nepal.md`; your own Itahari data;
  **not shipped**; nothing invented). Missing metrics shown as —.

## Limitations
CPU checkpoint on a documented subset is **not** production accuracy; full RDD2022 + GPU + longer schedule
recommended; baseline ≠ trained; accuracy varies with image quality/conditions; SQLite single-file.
