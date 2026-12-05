"""Tests for Pascal VOC -> YOLO conversion and splitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.dataset_converter import (
    VocBox, build_yolo_dataset, parse_voc_xml, voc_box_to_yolo, generate_statistics,
    stratified_sample,
)

VOC_TEMPLATE = """<annotation>
  <folder>images</folder><filename>{fname}</filename>
  <size><width>{w}</width><height>{h}</height><depth>3</depth></size>
  <object><name>{label}</name><bndbox>
    <xmin>{xmin}</xmin><ymin>{ymin}</ymin><xmax>{xmax}</xmax><ymax>{ymax}</ymax>
  </bndbox></object>
</annotation>"""


def _make_rdd_country(root: Path, country="Japan", n=10, label="D00"):
    train = root / country / "train"
    imgdir = train / "images"; xmldir = train / "annotations" / "xmls"
    imgdir.mkdir(parents=True); xmldir.mkdir(parents=True)
    for i in range(n):
        fname = f"img_{i}.jpg"
        Image.new("RGB", (100, 100), (i * 5 % 255, 100, 100)).save(imgdir / fname)
        (xmldir / f"img_{i}.xml").write_text(
            VOC_TEMPLATE.format(fname=fname, w=100, h=100, label=label, xmin=10, ymin=10, xmax=50, ymax=50)
        )
    return root


def test_voc_to_yolo_math():
    box = VocBox("D00", 10, 10, 50, 50)
    cid, xc, yc, w, h = voc_box_to_yolo(box, 100, 100)
    assert cid == 0
    assert xc == pytest.approx(0.3) and yc == pytest.approx(0.3)
    assert w == pytest.approx(0.4) and h == pytest.approx(0.4)


def test_label_mapping_all_four():
    for label, cid in [("D00", 0), ("D10", 1), ("D20", 2), ("D40", 3)]:
        assert voc_box_to_yolo(VocBox(label, 0, 0, 10, 10), 100, 100)[0] == cid


def test_parse_voc_skips_non_target_and_degenerate(tmp_path):
    xml = tmp_path / "a.xml"
    xml.write_text(
        "<annotation><size><width>100</width><height>100</height></size>"
        "<object><name>D00</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>50</xmax><ymax>50</ymax></bndbox></object>"
        "<object><name>D43</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>5</xmax><ymax>5</ymax></bndbox></object>"
        "<object><name>D00</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>10</xmax><ymax>10</ymax></bndbox></object>"
        "</annotation>"
    )
    ann = parse_voc_xml(xml)
    assert len(ann.boxes) == 1 and ann.boxes[0].label == "D00"


def test_build_dataset_splits_no_leakage(tmp_path):
    raw = _make_rdd_country(tmp_path / "raw", n=20)
    out = tmp_path / "splits"
    stats = build_yolo_dataset(raw_root=raw, out_root=out, seed=42)
    assert stats["total_images"] == 20
    assert sum(stats["splits"].values()) == 20
    assert stats["class_distribution_total"]["Longitudinal Crack"] == 20
    # data.yaml
    yaml = (out / "data.yaml").read_text()
    assert "nc: 4" in yaml and "Pothole" in yaml
    # every image stem appears in exactly one split (no leakage)
    all_stems = []
    for split in ("train", "val", "test"):
        imgs = list((out / split / "images").glob("*"))
        lbls = list((out / split / "labels").glob("*.txt"))
        assert len(imgs) == len(lbls)
        all_stems += [p.stem for p in imgs]
    assert len(all_stems) == len(set(all_stems))
    # label file content valid YOLO
    sample = next((out / "train" / "labels").glob("*.txt"))
    parts = sample.read_text().split()
    assert len(parts) == 5 and int(parts[0]) in (0, 1, 2, 3)
    assert all(0.0 <= float(v) <= 1.0 for v in parts[1:])
    # stats recompute
    table = generate_statistics(out)
    assert table["count"].sum() == 20


def test_stratified_sample_keeps_rare_class():
    records = [{"labels": [(0, 0.5, 0.5, 0.1, 0.1)]} for _ in range(100)]
    records += [{"labels": [(3, 0.5, 0.5, 0.1, 0.1)]} for _ in range(3)]
    sample = stratified_sample(records, 10, seed=42)
    assert len(sample) == 10
    # All rare (Pothole) images must survive the cap.
    assert sum(1 for r in sample if r["labels"][0][0] == 3) == 3
    # No duplicate objects are introduced.
    assert len({id(r) for r in sample}) == 10


def test_build_dataset_max_images(tmp_path):
    raw = _make_rdd_country(tmp_path / "raw", n=20)
    out = tmp_path / "splits"
    stats = build_yolo_dataset(raw_root=raw, out_root=out, seed=42, max_images=7)
    assert stats["total_images"] == 7
    assert stats["parsed_images_before_sampling"] == 20
    assert stats["max_images"] == 7
    assert sum(stats["splits"].values()) == 7
    assert stats["class_distribution_total"]["Longitudinal Crack"] == 7


def test_build_dataset_missing_root(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_yolo_dataset(raw_root=tmp_path / "nope", out_root=tmp_path / "o")


def test_only_with_target_boxes_filter(tmp_path):
    raw = _make_rdd_country(tmp_path / "raw", n=4, label="D43")  # non-target class only
    with pytest.raises(ValueError):
        build_yolo_dataset(raw_root=raw, out_root=tmp_path / "o")
