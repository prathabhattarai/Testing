"""Shared utilities: logging, filesystem helpers, and safe JSON I/O."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
_LOGGER_NAME = "roadguard"


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a configured logger. Safe to call multiple times."""
    logger = logging.getLogger(name or _LOGGER_NAME)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------
def ensure_parent(path: Path) -> Path:
    """Create the parent directory of ``path`` if needed; return ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def is_safe_filename(name: str) -> bool:
    """Reject filenames that could escape a target directory."""
    if not name or name in {".", ".."}:
        return False
    p = Path(name)
    return p.name == name and not p.is_absolute()


def read_json(path: Path, default: Any = None) -> Any:
    """Read JSON from ``path``; return ``default`` if missing/invalid."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return default


def write_json(path: Path, data: Any, indent: int = 2) -> Path:
    """Write ``data`` as JSON to ``path`` (creating parents)."""
    ensure_parent(Path(path))
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=indent, default=str)
    return Path(path)
