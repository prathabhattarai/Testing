"""Streamlit AppTest: every page renders without raising."""

from __future__ import annotations

import pytest
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]

PAGES = [
    "app.py",
    "pages/1_Dashboard.py",
    "pages/2_Detect_Road_Damage.py",
    "pages/3_Reports.py",
    "pages/4_Map_View.py",
    "pages/5_Model_Performance.py",
    "pages/6_About.py",
]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_error(page):
    at = AppTest.from_file(str(ROOT / page), default_timeout=60)
    at.run()
    assert not at.exception, f"{page} raised: {at.exception}"
