"""image_preprocessing.py

Functions for resizing, grayscale conversion, edge detection and contrast operations.
"""
from __future__ import annotations

import numpy as np
from typing import Tuple

try:
    import cv2
    HAS_CV2 = True
except Exception:
    cv2 = None  # type: ignore
    HAS_CV2 = False

from PIL import Image, ImageOps


def resize_for_terminal(image: np.ndarray, target_width: int = 80) -> np.ndarray:
    """Resize the image to fit into terminal width (characters).

    Uses OpenCV when available, otherwise falls back to Pillow. Adjusts height
    to account for terminal character aspect ratio.
    """
    h, w = image.shape[:2]
    if w <= target_width:
        return image.copy()

    aspect_ratio = h / w
    char_aspect = 0.55
    new_w = int(target_width)
    new_h = max(1, int(aspect_ratio * new_w * char_aspect))

    if HAS_CV2:
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return resized

    # Pillow fallback (expects RGB order)
    pil = Image.fromarray(image)
    pil = pil.resize((new_w, new_h), Image.LANCZOS)
    return np.asarray(pil)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert image to single-channel uint8 grayscale. Works without cv2.

    Preserves input if already single-channel.
    """
    if image is None:
        return np.array([], dtype='uint8')
    if image.ndim == 2:
        return image.astype('uint8')
    if HAS_CV2:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    pil = Image.fromarray(image)
    gray = pil.convert('L')
    return np.asarray(gray).astype('uint8')


def apply_canny_edges(gray: np.ndarray, low_threshold: int = 100, high_threshold: int = 200) -> np.ndarray:
    """Return an edge-like image suitable for ASCII mapping.

    If OpenCV is available, use Canny. Otherwise use a Sobel-like gradient magnitude
    computed with numpy as a graceful fallback.
    """
    if HAS_CV2:
        edges = cv2.Canny(gray, low_threshold, high_threshold)
        edges = cv2.normalize(edges, None, 0, 255, cv2.NORM_MINMAX)
        edges = 255 - edges
        return edges.astype('uint8')

    # Numpy-based gradient magnitude fallback
    arr = gray.astype('float32')
    gy, gx = np.gradient(arr)
    mag = np.hypot(gx, gy)
    mag = (mag / (mag.max() + 1e-6)) * 255.0
    mag = 255.0 - mag  # invert so edges are bright
    return mag.astype('uint8')


def apply_high_contrast(gray: np.ndarray) -> np.ndarray:
    """Increase contrast. Use CLAHE when available, otherwise PIL equalize.

    The goal is to improve local contrast for ASCII clarity.
    """
    if HAS_CV2:
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    pil = Image.fromarray(gray)
    enhanced = ImageOps.equalize(pil)
    return np.asarray(enhanced).astype('uint8')
