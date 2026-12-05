"""Tests for the evaluation pipeline (no model download required).

The real Ultralytics model is replaced with a deterministic stub so these tests
verify the *pipeline* (metric extraction, thresholds, artifact writing) rather
than model quality. Real metrics are produced separately by ``evaluate.py`` on
the held-out test split.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src import evaluation


class _FakeMetrics:
    def __init__(self):
        self.box = SimpleNamespace(
            mp=0.50,
            mr=0.40,
            map50=0.45,
            map=0.25,
            p=np.array([0.60, 0.20, 0.70, 0.50]),
            r=np.array([0.50, 0.10, 0.60, 0.40]),
            ap50=np.array([0.55, 0.15, 0.65, 0.45]),
            ap=np.array([0.30, 0.05, 0.40, 0.25]),
        )
        self.names = {0: "Longitudinal Crack", 1: "Transverse Crack", 2: "Alligator Crack", 3: "Pothole"}
        self.confusion_matrix = SimpleNamespace(matrix=np.array([[1, 0, 0, 0, 0], [0, 2, 0, 0, 1], [0, 0, 3, 0, 0], [0, 0, 0, 4, 0], [0, 0, 0, 0, 5]]))
        self.speed = {"preprocess": 1.0, "inference": 12.5, "postprocess": 2.0}


def test_evaluate_model_extracts_metrics_and_uses_low_conf(tmp_path, monkeypatch):
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("path: .\nnc: 4\n", encoding="utf-8")
    model_path = tmp_path / "best.pt"
    model_path.write_bytes(b"not-a-real-model")
    captured: dict = {}

    class _FakeYOLO:
        def __init__(self, path):
            self.path = path

        def val(self, **kwargs):
            captured.update(kwargs)
            return _FakeMetrics()

    import ultralytics

    monkeypatch.setattr(ultralytics, "YOLO", _FakeYOLO)
    monkeypatch.setattr("src.training.select_device", lambda _: "cpu")

    out = tmp_path / "eval"
    result = evaluation.evaluate_model(
        model_path=model_path, data_yaml=data_yaml, split="test", output_dir=out
    )

    assert captured["conf"] == pytest.approx(0.001)
    assert captured["split"] == "test"
    assert result["precision"] == pytest.approx(0.50)
    assert result["recall"] == pytest.approx(0.40)
    assert result["f1_score"] == pytest.approx(2 * 0.5 * 0.4 / 0.9)
    assert result["mAP50"] == pytest.approx(0.45)
    assert result["mAP50_95"] == pytest.approx(0.25)
    assert result["inference_time_ms"] == pytest.approx(12.5)
    assert len(result["per_class"]) == 4
    assert result["per_class"][1]["class_name"] == "Transverse Crack"
    assert result["per_class"][0]["f1_score"] == pytest.approx(2 * 0.6 * 0.5 / 1.1)
    assert result["confusion_matrix"] is not None

    saved = json.loads((out / "evaluation_metrics.json").read_text(encoding="utf-8"))
    assert saved["mAP50"] == pytest.approx(0.45)
    assert (out / "confusion_matrix.png").exists()
    assert (out / "confusion_matrix.png").stat().st_size > 0


def test_evaluate_model_missing_model_raises(tmp_path):
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("path: .\nnc: 4\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        evaluation.evaluate_model(model_path=tmp_path / "absent.pt", data_yaml=data_yaml)


def test_export_training_curves(tmp_path):
    results_csv = tmp_path / "results.csv"
    df = pd.DataFrame(
        {
            "epoch": [1, 2, 3],
            "train/box_loss": [2.0, 1.5, 1.2],
            "train/cls_loss": [5.0, 4.0, 3.0],
            "train/dfl_loss": [2.5, 2.0, 1.8],
            "val/box_loss": [2.2, 1.8, 1.4],
            "val/cls_loss": [4.8, 3.8, 3.2],
            "val/dfl_loss": [2.4, 2.1, 1.9],
        }
    )
    df.to_csv(results_csv, index=False)
    out = tmp_path / "curves"
    info = evaluation.export_training_curves(results_csv, out)

    assert info["available"] is True
    assert info["epochs"] == 3
    assert (out / "training_curves.png").exists()
    assert (out / "training_curves.png").stat().st_size > 0
    assert (out / "training_curves.csv").exists()


def test_export_training_curves_missing_file(tmp_path):
    info = evaluation.export_training_curves(tmp_path / "nope.csv", tmp_path / "out")
    assert info["available"] is False
    assert "not found" in info["reason"]


def test_load_evaluation_metrics_roundtrip(tmp_path):
    out = tmp_path / "eval"
    out.mkdir()
    payload = {"precision": 0.5, "mAP50": 0.4}
    (out / "evaluation_metrics.json").write_text(json.dumps(payload), encoding="utf-8")
    assert evaluation.load_evaluation_metrics(out) == payload
    assert evaluation.load_evaluation_metrics(tmp_path / "absent") is None
