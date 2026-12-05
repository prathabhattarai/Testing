"""Application startup test: app.py compiles, pages exist, DB initialises."""

from __future__ import annotations

import py_compile
from pathlib import Path

import config
from src.database import init_db

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_PAGES = [
    "1_Dashboard.py", "2_Detect_Road_Damage.py", "3_Reports.py",
    "4_Map_View.py", "5_Model_Performance.py", "6_About.py",
]


def test_app_compiles():
    py_compile.compile(str(ROOT / "app.py"), doraise=True)


def test_all_pages_exist_and_compile():
    for name in REQUIRED_PAGES:
        p = ROOT / "pages" / name
        assert p.exists(), name
        py_compile.compile(str(p), doraise=True)


def test_src_modules_compile():
    for mod in ["utils", "preprocessing", "dataset_converter", "detection", "training", "evaluation", "database", "ui"]:
        py_compile.compile(str(ROOT / "src" / f"{mod}.py"), doraise=True)


def test_db_init(tmp_path):
    p = tmp_path / "x.db"
    assert init_db(p).exists()


def test_config_directories():
    config.ensure_directories()
    assert config.DATA_SPLITS_DIR.exists() and config.TRAINED_MODELS_DIR.exists()
