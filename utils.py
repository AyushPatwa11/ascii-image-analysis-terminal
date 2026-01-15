"""utils.py

Utility helpers: terminal size detection and file validation.
"""
from __future__ import annotations

import shutil
from pathlib import Path


def get_terminal_width(default: int = 80) -> int:
    """Return current terminal width in characters. Fallback to `default` if unavailable."""
    try:
        size = shutil.get_terminal_size(fallback=(default, 24))
        return max(10, size.columns)
    except Exception:
        return default


def ensure_readable_file(path: Path) -> bool:
    """Return True if the path references a readable file.

    Simple validation to provide helpful CLI errors rather than stack traces.
    """
    try:
        return path.exists() and path.is_file()
    except Exception:
        return False
