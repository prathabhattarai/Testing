# Limitations and Future Work

## Dataset limitations

- The reported model was trained on a **2,000-image subset of RDD2022 India**, not
  the full 38,385-image multi-country RDD2022 training set. Full-scale accuracy is
  expected to be higher with more data and longer schedules.
- The subset is drawn from **3,223 India images that contain at least one target
  class**; 4,483 India images with no D00/D10/D20/D40 boxes were skipped.
- **D10 Transverse Crack is genuinely rare** (68 boxes in 60 images in India). All
  60 images were retained, but per-class D10 metrics remain statistically weak.
- RDD2022 is imbalanced: potholes dominate the object count. Precision/recall for
  rare cracks can be much lower than for potholes.
- Only four classes are modelled. Other RDD2022 labels (D01, D11, D43, D44, D50…)
  are discarded, so those damages are outside the model's label space.

## Training limitations

- Training ran on **CPU only** (AMD Ryzen 5 7520U, 8 threads, 14 GB RAM) for
  **30 epochs at 416 px**. It is not a long GPU schedule.
- A 1-epoch benchmark took ~4 minutes on 210 images; full training is deliberately
  bounded to keep the project reproducible on ordinary hardware.
- No extensive hyperparameter search was performed. Optimizer/learning rate were
  selected by Ultralytics' `optimizer=auto`.
- No Nepal-local dataset was collected for this submission. The Nepal collection
  guide exists (`docs/data_collection_nepal.md`), but no local images/labels are
  claimed or shipped.

## Evaluation limitations

- Metrics come from a single **300-image held-out test split** (seed 42). Small
  test sets produce noisy per-class estimates, especially for D10 (7 boxes).
- mAP is reported at the standard validation confidence (`0.001`) so the full PR
  curve is used; deployment uses 0.25 by default and will show fewer detections.
- Test images come from the same RDD2022 India distribution as training. Results
  do not prove generalisation to Nepal, other cameras, wet roads, night scenes,
  or severe class imbalance.
- Inference time was measured on CPU and will differ on other hardware.

## Application limitations

- The COCO baseline is **not** a road-damage model. It is shown only as a clearly
  labelled fallback; saving reports is disabled while it is active.
- No user authentication/roles; the app is intended for a single-user academic
  demonstration.
- SQLite is a single-file database; it is not designed for concurrent
  multi-user production.
- Locations are only plotted when real coordinates are entered. Manual
  coordinates are approximate and are marked as such. GPS is not extracted from
  image EXIF.
- The map uses OpenStreetMap tiles; an internet connection is needed to display
  the basemap.
- No PDF report export, email alerts, severity scoring, or maintenance
  prioritisation yet.

## Future work

1. Train on the full RDD2022 corpus and on locally collected Nepal images; use a
   GPU and a longer schedule (100–300 epochs) with proper hyperparameter search.
2. Collect and annotate Nepal road images (CVAT/Label Studio) and report a real
   public-vs-local comparison.
3. Add test-time augmentation, larger input resolution (640/1280), and stronger
   augmentation for thin cracks.
4. Export to ONNX/OpenVINO/TensorRT for faster CPU/edge inference.
5. Add video/streaming detection and duplicate-report suppression.
6. Add severity scoring, maintenance prioritisation, and PDF/CSV report bundles.
7. Add authentication, roles, and audit logs for multi-user deployment; migrate
   SQLite to PostgreSQL if needed.
8. Add active learning from “Incorrect Detection” review feedback.
9. Add consent-based GPS/EXIF extraction and map clustering.
10. Expand automated tests with real-model regression images and CI.
