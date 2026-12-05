# RoadGuard AI — Final Completion TODO

Live checklist for the final-submission completion effort. Updated as tasks are verified.

## Phase 1 — Dataset
- [x] Verify RDD2022 download size (13,264,172,619 bytes) and MD5 (`b62bd51d2ffcfaa76c60f234f0cc2bb3`)
- [x] Pass `unzip -t`
- [x] Extract a country (India) from the nested archive
- [x] Inspect real images + Pascal VOC XML
- [x] Convert VOC → YOLO (D00→0, D10→1, D20→2, D40→3)
- [x] Create leakage-free train/val/test splits
- [x] Generate `data/splits/data.yaml` + `dataset_stats.json`
- [x] Record dataset scale/limitations honestly

## Phase 2 — Model training
- [x] Confirm hardware limits (CPU-only, 8 threads, 14 GB RAM)
- [x] Benchmark one epoch on the subset (210 images, 416 px: ~4 min wall time)
- [ ] Train YOLO11n from `yolo11n.pt`
- [ ] Save `best.pt` / `last.pt` / `results.csv`
- [ ] Verify the trained model has exactly 4 road-damage classes
- [ ] Run real predictions on held-out road images

## Phase 3 — Evaluation
- [ ] Evaluate on the held-out test split
- [ ] Record Precision, Recall, F1, mAP@0.50, mAP@0.50:0.95
- [ ] Save per-class metrics, confusion matrix, PR curve
- [ ] Save training/validation loss curves
- [ ] Record inference time
- [ ] Record experiment row in SQLite

## Phase 4 — Application integration
- [ ] Confirm Model Performance page reads real artifacts
- [ ] Verify Detect page uses trained `best.pt`
- [ ] Verify Dashboard uses real DB data
- [ ] Verify Reports, Map, About pages

## Phase 5 — Database
- [ ] Verify persistence, multiple detections, coordinates, review status
- [ ] Verify search/filter/update/delete/CSV export with real data

## Phase 6 — Testing
- [ ] Run full suite
- [ ] Add training/evaluation smoke tests
- [ ] Add seeded-DB page tests
- [ ] Test real road images, no-damage, invalid uploads

## Phase 7 — Documentation
- [ ] Update README with actual results
- [ ] Update dataset/model/testing docs
- [ ] Remove misleading “shipped checkpoint” claims
- [ ] Add user guide + limitations

## Phase 8 — Screenshots
- [ ] Dashboard
- [ ] Detection (with boxes)
- [ ] Multiple detections / no damage
- [ ] Reports
- [ ] Map
- [ ] Model Performance
- [ ] About
- [ ] Save under `docs/screenshots/`

## Phase 9 — Final verification
- [ ] App launches and serves
- [ ] Trained model loads
- [ ] All four classes supported
- [ ] Real predictions work
- [ ] DB/reports/map work
- [ ] Metrics are real
- [ ] Tests pass
- [ ] Documentation accurate
