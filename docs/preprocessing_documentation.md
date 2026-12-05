# Preprocessing Documentation

Source: `src/preprocessing.py` and `src/dataset_converter.py`.

## Upload validation

`validate_uploaded_bytes()` and `validate_image_file()` reject:

| Check | Rule |
|---|---|
| Extension | `.jpg`, `.jpeg`, `.png` (case-insensitive) |
| Empty file | 0 bytes rejected |
| Size limit | 15 MB (`config.MAX_UPLOAD_BYTES`) |
| Decodability | Pillow `verify()`; truncated/corrupt files rejected |
| Minimum dimensions | 32 × 32 px (`config.MIN_IMAGE_SIZE`) |
| Path safety | The stored filename is prefixed with a UUID; no user path is executed |

The original uploaded bytes are written unchanged to `data/processed/uploads/`.
Annotated/processed copies go to `outputs/annotated_images/`, so the original is
never overwritten.

## Colour handling

- RGB is the working colour space.
- Grayscale images are replicated to three channels.
- RGBA images are converted to RGB (alpha dropped).
- OpenCV loads BGR and converts to RGB before inference.

## Letterbox

`letterbox(img, size)` preserves aspect ratio, resizes with `INTER_AREA`, and
pads with YOLO grey `(114, 114, 114)` to a square canvas. Ultralytics performs its
own letterboxing during training/inference; this helper is available for custom
pipelines and tests.

## Bounding-box visualisation

`draw_detections()` draws a coloured rectangle and a readable label
(`class + confidence`) for each detection. Class colours are fixed by class ID so
the same damage type keeps the same colour across images. Coordinates are clamped
to the image bounds to avoid OpenCV errors.

## Annotation conversion (Pascal VOC → YOLO)

For each XML object:

```
x_center = ((xmin + xmax) / 2) / image_width
y_center = ((ymin + ymax) / 2) / image_height
width    = (xmax - xmin) / image_width
height   = (ymax - ymin) / image_height
```

- XML is parsed with `lxml` using `resolve_entities=False, no_network=True`.
- Only `D00`, `D10`, `D20`, `D40` are kept and mapped to IDs 0–3.
- Degenerate boxes (zero/negative width or height) and out-of-range values are
  skipped.
- Images with no target boxes are skipped by default.
- One `.txt` per image; every row is `class_id x_center y_center width height`.
- Splits are assigned **per image** before copying, so the same source image can
  never appear in two splits (no leakage).
- Optional `--augment-train` writes extra augmented copies only into the training
  split, with matching label files.

## Verification performed on this submission

- 2,000 images converted; 4,245 boxes.
- 0 malformed rows, 0 coordinates outside `[0, 1]`.
- 0 image-stem overlaps between train/val/test.
- Visual annotation overlay saved as
  `outputs/dataset_stats/real_annotation_check.png`.
