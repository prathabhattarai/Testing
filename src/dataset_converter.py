"""Convert Pascal VOC XML annotations (RDD2022) into YOLO format.

- Keeps only the four target classes: D00, D10, D20, D40.
- Splits *per image* into train/val/test with a fixed seed -> no data leakage.
- Copies images into ``data/splits/<split>/images`` and writes matching labels
  into ``data/splits/<split>/labels``.
- Emits ``data/splits/data.yaml``.
- Produces dataset statistics + visualisations.
"""

from __future__ import annotations

import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from lxml import etree

import config
from src.utils import get_logger, write_json

logger = get_logger(__name__)

TARGET_LABELS: set[str] = set(config.RDD2022_LABEL_MAP.keys())  # D00,D10,D20,D40

IMAGE_EXTS: tuple[str, ...] = config.ALLOWED_IMAGE_EXTENSIONS + (".JPG", ".JPEG", ".PNG")


# ---------------------------------------------------------------------------
# VOC parsing
# ---------------------------------------------------------------------------
@dataclass
class VocBox:
    label: str
    x_min: float
    y_min: float
    x_max: float
    y_max: float


@dataclass
class VocAnnotation:
    image_path: Path | None
    width: int
    height: int
    boxes: list[VocBox] = field(default_factory=list)


def _parse_xml_safe(xml_path: Path) -> etree._Element:
    """Parse XML safely (no external entities / network)."""
    parser = etree.XMLParser(resolve_entities=False, no_network=True, recover=False)
    return etree.parse(str(xml_path), parser).getroot()


def parse_voc_xml(xml_path: str | Path, image_root: Path | None = None) -> VocAnnotation:
    """Parse a Pascal VOC XML file into a :class:`VocAnnotation`.

    Bounding boxes that are invalid (degenerate / out of range) are dropped.
    Only target classes are retained.
    """
    xml_path = Path(xml_path)
    root = _parse_xml_safe(xml_path)

    size = root.find("size")
    width = int(float(size.findtext("width", "0"))) if size is not None else 0
    height = int(float(size.findtext("height", "0"))) if size is not None else 0

    filename = root.findtext("filename") or (xml_path.stem + ".jpg")
    image_path = None
    if image_root is not None:
        candidate = image_root / filename
        if candidate.exists():
            image_path = candidate
        else:
            # fall back to matching stem with any allowed extension
            for ext in IMAGE_EXTS:
                alt = image_root / (xml_path.stem + ext)
                if alt.exists():
                    image_path = alt
                    break

    boxes: list[VocBox] = []
    for obj in root.findall("object"):
        label = (obj.findtext("name") or "").strip()
        if label not in TARGET_LABELS:
            continue  # skip non-target classes (D01,D11,D43,D44,D50,...)
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        try:
            x_min = float(bnd.findtext("xmin", "nan"))
            y_min = float(bnd.findtext("ymin", "nan"))
            x_max = float(bnd.findtext("xmax", "nan"))
            y_max = float(bnd.findtext("ymax", "nan"))
        except ValueError:
            continue
        if any(np.isnan(v) for v in (x_min, y_min, x_max, y_max)):
            continue
        # sanitise ordering
        x_min, x_max = sorted((x_min, x_max))
        y_min, y_max = sorted((y_min, y_max))
        # clamp to image bounds if dimensions known
        if width > 0 and height > 0:
            x_min = max(0.0, min(x_min, width))
            x_max = max(0.0, min(x_max, width))
            y_min = max(0.0, min(y_min, height))
            y_max = max(0.0, min(y_max, height))
        if x_max - x_min <= 1.0 or y_max - y_min <= 1.0:
            continue  # degenerate box
        boxes.append(VocBox(label, x_min, y_min, x_max, y_max))

    return VocAnnotation(image_path, width, height, boxes)


def voc_box_to_yolo(box: VocBox, width: int, height: int) -> tuple[int, float, float, float, float]:
    """Convert a VOC box to ``(class_id, x_center, y_center, w, h)`` normalised."""
    if width <= 0 or height <= 0:
        raise ValueError("width/height must be positive")
    class_id = config.RDD2022_LABEL_MAP[box.label]
    x_center = ((box.x_min + box.x_max) / 2.0) / width
    y_center = ((box.y_min + box.y_max) / 2.0) / height
    w = (box.x_max - box.x_min) / width
    h = (box.y_max - box.y_min) / height
    clamp = lambda v: max(0.0, min(1.0, v))  # noqa: E731
    return class_id, clamp(x_center), clamp(y_center), clamp(w), clamp(h)


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------
def apply_augmentations(image_rgb: np.ndarray, rng: random.Random) -> list[np.ndarray]:
    """Return a list of augmented copies of an RGB image (geometry-safe).

    NOTE: for *training* we rely on Ultralytics' built-in on-the-fly
    augmentation. This helper exists to materialise augmented copies when a
    physically expanded dataset is desired (labels for boxes are preserved by
    only using colour/noise/blur transforms here, not geometric ones).
    """
    import cv2

    variants: list[np.ndarray] = []
    img = image_rgb.astype(np.uint8)

    # brightness / contrast
    alpha = 1.0 + rng.uniform(-0.2, 0.2)
    beta = rng.randint(-25, 25)
    variants.append(cv2.convertScaleAbs(img, alpha=alpha, beta=beta))
    # horizontal flip is geometric; caller must mirror boxes, so we expose it
    # separately rather than silently breaking labels.
    # gaussian noise
    noise = np.random.normal(0, 8, img.shape).astype(np.float32)
    noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    variants.append(noisy)
    # slight blur
    variants.append(cv2.GaussianBlur(img, (3, 3), 0))
    return variants


def horizontal_flip(image_rgb: np.ndarray, yolo_labels: list[tuple]) -> tuple[np.ndarray, list[tuple]]:
    """Flip image horizontally AND mirror YOLO boxes (label-preserving)."""
    import cv2

    flipped = cv2.flip(image_rgb, 1)
    new_labels = [(cid, 1.0 - xc, yc, w, h) for (cid, xc, yc, w, h) in yolo_labels]
    return flipped, new_labels


# ---------------------------------------------------------------------------
# Dataset building
# ---------------------------------------------------------------------------
def find_voc_pairs(raw_root: str | Path) -> list[tuple[Path, Path]]:
    """Find (image, xml) pairs under an RDD2022-style tree.

    Robust to layout differences: builds a stem->image index across the whole
    tree, then matches each XML by filename (or the <filename> tag inside it).
    """
    raw_root = Path(raw_root)
    image_exts = {".jpg", ".jpeg", ".png"}
    images_by_stem: dict[str, Path] = {}
    for img in raw_root.rglob("*"):
        if img.is_file() and img.suffix.lower() in image_exts:
            images_by_stem.setdefault(img.stem.lower(), img)

    pairs: list[tuple[Path, Path]] = []
    for xml in sorted(raw_root.rglob("*.xml")):
        img = images_by_stem.get(xml.stem.lower())
        if img is None:
            # fall back to the <filename> tag inside the XML
            try:
                root = _parse_xml_safe(xml)
                fname = root.findtext("filename")
                if fname:
                    stem = Path(fname).stem.lower()
                    img = images_by_stem.get(stem)
            except Exception:  # noqa: BLE001
                img = None
        if img is not None:
            pairs.append((img, xml))
    return pairs


def stratified_sample(records: list[dict], max_images: int, seed: int) -> list[dict]:
    """Deterministically select ``max_images`` records, favouring rare classes.

    Each image is assigned to the group of its rarest class (by global object
    count), then groups are drawn round-robin from rarest to most common. This
    keeps potholes (usually the rarest class) represented in a CPU-friendly
    subset instead of letting random sampling almost remove them.
    """
    if max_images <= 0 or len(records) <= max_images:
        return list(records)

    frequency: Counter = Counter()
    for rec in records:
        for cid, *_ in rec["labels"]:
            frequency[cid] += 1

    groups: dict[int, list[dict]] = defaultdict(list)
    for rec in records:
        classes = {cid for cid, *_ in rec["labels"]}
        # Rarest class present in this image (fallback for empty labels).
        key = min(classes, key=lambda c: frequency.get(c, 0)) if classes else -1
        groups[key].append(rec)

    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    ordered_keys = sorted(groups, key=lambda c: frequency.get(c, 0))

    selected: list[dict] = []
    while len(selected) < max_images and any(groups[k] for k in ordered_keys):
        for key in ordered_keys:
            if len(selected) >= max_images:
                break
            if groups[key]:
                selected.append(groups[key].pop())
    rng.shuffle(selected)  # avoid ordering artefacts before splitting
    return selected


def build_yolo_dataset(
    raw_root: str | Path,
    out_root: str | Path = config.DATA_SPLITS_DIR,
    train_ratio: float = config.TRAIN_RATIO,
    val_ratio: float = config.VAL_RATIO,
    test_ratio: float = config.TEST_RATIO,
    seed: int = config.RANDOM_SEED,
    only_with_target_boxes: bool = True,
    augment_train: bool = False,
    max_images: int | None = None,
) -> dict:
    """Convert an RDD2022 raw tree into a YOLO dataset with splits.

    Returns a statistics dict (also written to ``dataset_stats.json``).
    """
    raw_root = Path(raw_root)
    out_root = Path(out_root)
    if not raw_root.exists():
        raise FileNotFoundError(f"Raw dataset root not found: {raw_root}")
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train/val/test ratios must sum to 1.0")

    pairs = find_voc_pairs(raw_root)
    logger.info("Found %d (image, xml) pairs under %s", len(pairs), raw_root)
    if not pairs:
        raise FileNotFoundError(f"No Pascal VOC XML annotations found under {raw_root}")

    # Parse + filter
    records: list[dict] = []
    skipped_empty = 0
    for img_path, xml_path in pairs:
        ann = parse_voc_xml(xml_path, image_root=img_path.parent)
        width, height = ann.width, ann.height
        # if dimensions missing, read from the image
        if width <= 0 or height <= 0:
            try:
                from PIL import Image

                with Image.open(img_path) as im:
                    width, height = im.size
            except OSError:
                continue
        if not ann.boxes:
            skipped_empty += 1
            if only_with_target_boxes:
                continue
        yolo = [voc_box_to_yolo(b, width, height) for b in ann.boxes]
        records.append({"image": img_path, "labels": yolo, "width": width, "height": height})

    if not records:
        raise ValueError("No images with target-class annotations were found.")

    total_before_sampling = len(records)
    if max_images is not None and max_images > 0:
        records = stratified_sample(records, max_images, seed)
        logger.info("Subsampled %d -> %d images (rare-class aware)", total_before_sampling, len(records))

    # Shuffle per image (no leakage): each source image lands in exactly one split.
    rng = random.Random(seed)
    rng.shuffle(records)
    n = len(records)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    splits = {
        "train": records[:n_train],
        "val": records[n_train:n_train + n_val],
        "test": records[n_train + n_val:],
    }

    # Build output dirs (clean previous outputs to avoid duplicates/leakage)
    import shutil as _shutil
    for split in splits:
        for sub in ("images", "labels"):
            d = out_root / split / sub
            if d.exists():
                _shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

    split_counts: dict[str, int] = {}
    split_class_counts: dict[str, Counter] = {s: Counter() for s in splits}

    for split, items in splits.items():
        written = 0
        for rec in items:
            img_path: Path = rec["image"]
            stem = img_path.stem
            dest_img = out_root / split / "images" / (stem + img_path.suffix.lower())
            dest_lbl = out_root / split / "labels" / (stem + ".txt")
            if dest_img.exists():  # avoid clobbering duplicate stems across countries
                dest_img = out_root / split / "images" / (img_path.parent.parent.name + "_" + stem + img_path.suffix.lower())
                dest_lbl = out_root / split / "labels" / (img_path.parent.parent.name + "_" + stem + ".txt")
            shutil.copy2(img_path, dest_img)
            label_lines = [f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for cid, xc, yc, w, h in rec["labels"]]
            dest_lbl.write_text("\n".join(label_lines), encoding="utf-8")
            for cid, *_ in rec["labels"]:
                split_class_counts[split][config.CLASS_ID_TO_NAME[cid]] += 1
            written += 1

            # optional physically-augmented copies (train split only)
            if augment_train and split == "train" and rec["labels"]:
                from PIL import Image

                with Image.open(img_path) as im:
                    arr = np.array(im.convert("RGB"))
                for i, aug in enumerate(apply_augmentations(arr, random.Random(seed + written + i))):
                    a_img = out_root / split / "images" / f"{dest_img.stem}_aug{i}{dest_img.suffix}"
                    a_lbl = out_root / split / "labels" / f"{dest_img.stem}_aug{i}.txt"
                    Image.fromarray(aug).save(a_img)
                    a_lbl.write_text("\n".join(label_lines), encoding="utf-8")
        split_counts[split] = written

    # data.yaml
    yaml_path = out_root / "data.yaml"
    yaml_text = (
        f"path: {out_root.resolve()}\n"
        f"train: train/images\n"
        f"val: val/images\n"
        f"test: test/images\n"
        f"nc: {len(config.DAMAGE_CLASSES)}\n"
        f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(config.DAMAGE_CLASSES))
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")

    selected_class_counts: Counter = Counter()
    for counts in split_class_counts.values():
        selected_class_counts.update(counts)

    stats = {
        "source_root": str(raw_root),
        "total_images": n,
        "parsed_images_before_sampling": total_before_sampling,
        "max_images": max_images,
        "skipped_images_without_target_boxes": skipped_empty,
        "splits": split_counts,
        "class_distribution_total": {name: selected_class_counts.get(name, 0) for name in config.DAMAGE_CLASSES},
        "class_distribution_per_split": {s: dict(c) for s, c in split_class_counts.items()},
        "classes": config.DAMAGE_CLASSES,
        "rdd2022_label_map": config.RDD2022_LABEL_MAP,
        "seed": seed,
        "data_yaml": str(yaml_path),
    }
    write_json(out_root / "dataset_stats.json", stats)
    logger.info("Dataset built: %s", split_counts)
    return stats


def generate_statistics(out_root: str | Path = config.DATA_SPLITS_DIR) -> pd.DataFrame:
    """Recompute class counts from generated YOLO label files -> DataFrame."""
    out_root = Path(out_root)
    rows = []
    for split in ("train", "val", "test"):
        lbl_dir = out_root / split / "labels"
        if not lbl_dir.exists():
            continue
        counter: Counter = Counter()
        for lbl in lbl_dir.glob("*.txt"):
            for line in lbl.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                cid = int(line.split()[0])
                counter[config.CLASS_ID_TO_NAME.get(cid, str(cid))] += 1
        for name in config.DAMAGE_CLASSES:
            rows.append({"split": split, "class": name, "count": counter.get(name, 0)})
    return pd.DataFrame(rows)


def visualize_dataset(out_root: str | Path = config.DATA_SPLITS_DIR,
                      save_dir: str | Path | None = None) -> Path:
    """Save class-distribution + per-split charts. Returns output dir."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_root = Path(out_root)
    save_dir = Path(save_dir) if save_dir else (config.OUTPUTS_DIR / "dataset_stats")
    save_dir.mkdir(parents=True, exist_ok=True)
    df = generate_statistics(out_root)

    # class distribution (total)
    total = df.groupby("class")["count"].sum().reindex(config.DAMAGE_CLASSES).fillna(0)
    fig, ax = plt.subplots(figsize=(8, 5))
    total.plot(kind="bar", ax=ax, color="#2E86DE")
    ax.set_title("Class distribution (all splits)")
    ax.set_ylabel("Number of annotated objects")
    plt.tight_layout(); fig.savefig(save_dir / "class_distribution.png", dpi=120); plt.close(fig)

    # per-split
    pivot = df.pivot_table(index="class", columns="split", values="count", fill_value=0).reindex(config.DAMAGE_CLASSES)
    fig, ax = plt.subplots(figsize=(9, 5))
    pivot.plot(kind="bar", ax=ax)
    ax.set_title("Class distribution per split")
    plt.tight_layout(); fig.savefig(save_dir / "class_distribution_per_split.png", dpi=120); plt.close(fig)

    df.to_csv(save_dir / "class_distribution.csv", index=False)
    return save_dir
