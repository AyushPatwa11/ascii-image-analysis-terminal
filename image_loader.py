"""image_loader.py

Responsible for robust image loading using Pillow and returning numpy arrays.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

from PIL import Image
import numpy as np


def load_image(path: str) -> np.ndarray:
    """Load an image from disk and return as an RGB numpy array (H, W, 3) uint8.

    Uses Pillow for broad compatibility with image formats and to avoid CV2 BGR surprises.
    """
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    with Image.open(p) as img:
        img = img.convert("RGB")
        arr = np.asarray(img)

    return arr
