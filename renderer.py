"""renderer.py

Functions to print ASCII art to terminal and save to file.
"""
from __future__ import annotations

from typing import List


def render_ascii_to_terminal(lines: List[str]) -> None:
    """Print ASCII art lines to stdout. Keeps fidelity by not adding extra spaces."""
    for line in lines:
        print(line)


def save_ascii_to_file(lines: List[str], path: str) -> None:
    """Persist ASCII art as UTF-8 text file.

    Overwrites file if it exists. Caller should handle exceptions.
    """
    with open(path, "w", encoding="utf-8") as fh:
        for line in lines:
            fh.write(line + "\n")
