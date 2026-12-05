# Dataset Documentation

## Primary dataset: RDD2022
**RDD2022 – Road Damage Dataset**, multi-national, released through **CRDDC'2022**.
- Official repo: https://github.com/sekilab/RoadDamageDetector
- Figshare: https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547
- Challenge: https://orddc2024.sekilab.global/data/
- **Not Kaggle.** Genuine research dataset. **Large datasets are not committed to GitHub.**

## Structure (from `Directory_Structure_CRDDC_RDD2022.txt`)
Per country (`Japan`, `India`, `Czech`, `Norway`, `United_States`, `China_MotorBike`, `China_Drone`):
```
<Country>/train/images/*.jpg
<Country>/train/annotations/xmls/*.xml   (Pascal VOC)
<Country>/test/images/*.jpg               (no labels)
```
`label_map.pbtxt` lists `D00,D10,D20,D40`. **Pascal VOC XML** annotations.

## Classes
Source includes `D00,D10,D20,D40` + others (`D01,D11,D43,D44,D50,...`). **We keep four:**
| RDD2022 | Class ID | Class |
|---|---|---|
| D00 | 0 | Longitudinal Crack |
| D10 | 1 | Transverse Crack |
| D20 | 2 | Alligator Crack |
| D40 | 3 | Pothole |

Non-target classes are **dropped**; degenerate/out-of-range boxes dropped; images without target boxes
skipped by default.

## Conversion (Pascal VOC → YOLO)
`python convert_dataset.py --raw data/raw/RDD2022 --out data/splits`
- `src/dataset_converter.py` parses XML safely (`lxml`, no external entities).
- YOLO line: `class_id x_center y_center width height`, **normalised [0,1]**; one `.txt` per image.
- **Split per image** train/val/test (0.70/0.15/0.15, seed 42) → **no data leakage**.
- `data.yaml` emitted (`nc: 4`, names, train/val/test paths).
- `dataset_stats.json` + charts (`class_distribution*.png`).

## Verified download (this project)

| Check | Value |
|---|---|
| File | `data/raw/RDD2022_released_through_CRDDC2022.zip` |
| Size | **13,264,172,619 bytes** (matches the Figshare file) |
| MD5 | **`b62bd51d2ffcfaa76c60f234f0cc2bb3`** (matches the official checksum) |
| Integrity | `unzip -t` → **No errors detected** |
| Nested members | `China_Drone`, `China_MotorBike`, `Czech`, `India`, `Japan`, `Norway`, `United_States` |

The outer archive stores each country as a **nested zip**. For CPU training we extracted
`RDD2022/India.zip` (526,709,145 bytes) and verified it with `unzip -t` before extraction.

### India (genuine RDD2022 data used here)

| Item | Count |
|---|---|
| Annotated training images (XML) | **7,706** |
| Unlabelled test images | **1,959** |
| Images containing ≥1 of D00/D10/D20/D40 | **3,223** |
| XML with no objects | 3,921 |
| Images with no target-class box | 4,483 |

Target-class object counts in India's training annotations:

| Code | Class | Objects | Images containing class |
|---|---|---|---|
| D00 | Longitudinal Crack | 1,555 | 1,109 |
| D10 | Transverse Crack | **68** | **60** |
| D20 | Alligator Crack | 2,021 | 1,758 |
| D40 | Pothole | 3,187 | 1,530 |

`D10` is genuinely rare. The final subset therefore uses **all 60 D10 images** by construction.

### Actual prepared subset (used for the reported model)

```bash
python convert_dataset.py --raw data/raw/RDD2022 --out data/splits --max-images 2000
```

| Split | Images | D00 boxes | D10 boxes | D20 boxes | D40 boxes |
|---|---|---|---|---|---|
| Train | 1,400 | 671 | 55 | 740 | 1,578 |
| Val | 300 | 148 | 6 | 169 | 260 |
| Test | 300 | 133 | 7 | 154 | 324 |
| **Total** | **2,000** | **952** | **68** | **1,063** | **2,162** |

- Source pool: 3,223 annotated India images → rare-class-aware subset of **2,000**.
- Split seed: **42**; 70/15/15; **0 filename overlaps** between train/val/test (verified).
- Labels: 4,245 boxes in total; **0 malformed / out-of-range** YOLO rows (verified).
- Generated: `data/splits/data.yaml`, `data/splits/dataset_stats.json`,
  `outputs/dataset_stats/{class_distribution.png,class_distribution_per_split.png,real_annotation_check.png}`.
- This is a **documented India subset, not the full 38,385-image RDD2022 training set**. Results must be
  interpreted with that limitation.

### Automated verification (real run)

```bash
python scripts/verify_dataset.py --data data/splits_india_2000
```

Result (`outputs/dataset_stats/verification.json`):

| Check | Result |
|---|---|
| Images / boxes | **2,000 / 4,245** |
| Train / val / test | 1,400 / 300 / 300 |
| Missing/orphan labels | **0 / 0** |
| Empty label files | **0** |
| Malformed / out-of-range rows | **0 / 0** |
| Corrupt images | **0** |
| Train↔val / train↔test / val↔test stem overlap | **0 / 0 / 0** |
| Manifest SHA-256 | `6ac775e8e67673ba91bf5c01e72d2cea9dd911129bfe71d6499f9640968f8efb` |
| Overall | **PASS** |

### Genuine full RDD2022 scale

From the official `File_List_CRDDC_RDD2022.txt`: **38,385 annotated training images (XML)** and
**47,420 JPGs** in total across seven countries.

| Country | Annotated images |
|---|---|
| China_Drone | 2,401 |
| China_MotorBike | 1,977 |
| Czech | 2,829 |
| India | 7,706 |
| Japan | 10,506 |
| Norway | 8,161 |
| United_States | 4,805 |

### CPU-friendly subset strategy

A full RDD2022 training run is designed for a GPU. On CPU-only machines use a documented subset:

```bash
python convert_dataset.py --raw data/raw/RDD2022 --out data/splits --max-images 2000
```

`--max-images N` performs a deterministic **rare-class-aware stratified sample**: each image is grouped by
its rarest class and groups are drawn rarest-first, so potholes are not randomly lost. The scale is recorded
honestly in `dataset_stats.json` (`max_images`, `parsed_images_before_sampling`).


## Class imbalance
`dataset_stats.json` + `generate_statistics()` reveal per-class counts. RDD2022 is imbalanced; mitigate
with augmentation, balanced sampling (optional), and inspecting per-class metrics. No claim of perfect balance.

## Augmentation
- **Ultralytics built-ins** during training (`mosaic`, `fliplr`, `hsv_*`, `translate`, `scale`, …).
- **Label-safe helpers**: `apply_augmentations` (brightness/contrast, noise, blur) + `horizontal_flip`
  (mirrors boxes); optional `--augment-train` materialised copies.
- Originals are **never modified**; processed/augmented copies go to separate dirs.

## Image preprocessing (`src/preprocessing.py`)
Load (OpenCV/Pillow), validate (extension/size/corrupt/too-small), RGB/alpha/grayscale handling, resize +
**letterbox**, normalised tensor, **bounding-box drawing**, annotated saving. Original unchanged.

## Local Nepal data
See `docs/data_collection_nepal.md`. Original images in `data/local_images/`, annotations in
`data/annotations/`, annotated export converted via `convert_dataset.py`. **No fabricated Nepal images or
labels.** Kept outside GitHub.

## Data leakage prevention
Per-image split; fixed seed; no augmented copy in a different split than its source; conversion only reads
`train` annotations; test split used only for evaluation.
