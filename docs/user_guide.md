# User Guide

## Start the application

```bash
cd RoadGuard-AI
source .venv/bin/activate
streamlit run app.py
```

Open <http://localhost:8501>. The sidebar has six pages.

## 1. Dashboard

Shows live SQLite statistics:

- total submitted reports and total detected objects;
- counts for potholes, longitudinal cracks, transverse cracks, alligator cracks;
- damage distribution pie chart;
- reports over time;
- most-reported real coordinates;
- recent reports and model status.

All numbers are computed from the database. With an empty database the page
shows helpful empty-state messages instead of invented values.

## 2. Detect Road Damage

1. Optionally open **Inference settings** and adjust confidence, IoU, or device.
2. Upload a JPG/JPEG/PNG road image.
3. Review the preview, file size, and dimensions.
4. Click **Run AI detection**.
5. Inspect the annotated image, detection count, inference time, maximum
   confidence, category chips, and per-object table.
6. Download the annotated PNG if required.
7. Optionally enter a latitude/longitude and notes, then **Save report**.

Location behaviour:

- Leave latitude/longitude empty → no location is stored.
- Enter coordinates manually → marked **approximate**.
- Choose `gps` only when the coordinates are genuinely from GPS.

The original image is stored unchanged. An annotated copy is stored separately.
Results persist across Streamlit reruns (including when the save form is
submitted).

> If no trained `models/trained/best.pt` exists, the page clearly labels the COCO
> baseline and **disables report saving**, so baseline output cannot pollute the
> road-damage database.

## 3. Reports Management

- Search by report ID, notes, category, or image path.
- Filter by damage type, review status, and date range.
- Export the filtered report summary as CSV.
- Select a report to view its stored image, details, primary bbox, and every
  per-object detection.
- Change review status: Pending / Reviewed / Incorrect Detection / Requires Inspection.
- Delete a report after ticking the confirmation checkbox (per-object rows are
  deleted by cascade).

## 4. Interactive Damage Map

- Filters by damage category and review status.
- Shows counts of filtered reports, reports with valid coordinates, and reports
  without coordinates.
- Folium/OpenStreetMap markers use category colours and popups.
- Only reports with real coordinates are plotted. No coordinates are fabricated.

## 5. Model Performance

- Model status and weight filename.
- Honest distinction between COCO baseline and trained road-damage model.
- Training record (device, epochs, image size, batch, learning rate, base model).
- **Evaluate trained model on test set** button (runs real Ultralytics validation).
- Precision, recall, F1, mAP@0.50, mAP@0.50:0.95, inference time.
- Per-class metrics table.
- Confusion matrix and training/validation loss curves.
- Dataset statistics and class distribution.
- Recorded experiment comparison table.
- Example annotated predictions.

If artifacts are missing, the page shows what must be run instead of fake numbers.

## 6. About / Documentation

Project introduction, technology stack, model explanation, dataset information,
workflow, limitations, and future improvements.

## Empty / untrained state

The application starts successfully without a trained model or dataset:

- Dashboard: “Setup required” badge and explanation.
- Detect: COCO baseline warning; saving disabled.
- Model Performance: instructions for training/evaluation; no invented metrics.
- Reports/Map: empty-state guidance.

## Reproducing a report end to end

1. Train the model (`docs/training_guide.md`).
2. Open **Detect Road Damage**, upload a real road image, run detection.
3. Save with optional coordinates.
4. Open **Reports** to review/update/export.
5. Open **Map** to see it plotted (if coordinates were provided).
6. Open **Dashboard** to see the totals update.
7. Restart Streamlit and confirm the report is still present.
