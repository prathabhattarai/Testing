"""Make project root importable for tests and isolate the SQLite database.

The Streamlit pages call ``init_db()`` without a path, so without this guard a
page-level test could write demo rows into the real ``database/roadguard.db``.
Tests must never pollute the submission database.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_TEST_DB_DIR = Path(tempfile.mkdtemp(prefix="roadguard_pytest_"))
os.environ.setdefault("ROADGUARD_DB_PATH", str(_TEST_DB_DIR / "roadguard.db"))
