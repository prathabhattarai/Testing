"""Friendly CLI error handling tests (no model download needed)."""

from __future__ import annotations

import sys

import pytest

import predict


def test_predict_missing_image_is_friendly(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(sys, "argv", ["predict.py", str(tmp_path / "missing.jpg")])
    code = predict.main()
    captured = capsys.readouterr()
    assert code == 2
    assert "Image not found" in captured.err
    assert "Traceback" not in captured.err


def test_evaluate_missing_model_is_friendly(monkeypatch, capsys, tmp_path):
    import evaluate

    data = tmp_path / "data.yaml"
    data.write_text("path: .\nnc: 4\n", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate.py", "--model", str(tmp_path / "absent.pt"), "--data", str(data), "--name", "x"],
    )
    code = evaluate.main()
    captured = capsys.readouterr()
    assert code == 2
    assert "Model not found" in captured.err
    assert "Traceback" not in captured.err
