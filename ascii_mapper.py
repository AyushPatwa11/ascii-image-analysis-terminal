"""ascii_mapper.py

Map pixel intensity values to ASCII characters using multiple density levels.

Mathematical mapping: index = int((pixel / 255) * (len(density)-1))
where darker pixels map to denser characters (start of density string).
"""
from __future__ import annotations

from typing import List
import numpy as np
from typing import Optional

# Density character sets from low detail to high detail (dark -> light)
DENSITIES = {
    "low": "@#S%?*+;:,. ",
    "medium": "@%#*+=-:. ",
    "high": (
        "$@B%8&WM#*oahkbdpqwmZ0QLCJUYXzcvunxrjft/\\|()1{}[]?-_+~<>i!lI;:,\"^`'. "
    ),
}


def map_pixels_to_ascii(
    gray: np.ndarray,
    density_level: str = "medium",
    mode: str = "normal",
    mask: Optional[np.ndarray] = None,
    highlight: bool = False,
    digitify: bool = False,
    gamma: float = 1.8,
    bg_threshold: int = 230,
) -> List[str]:
    """Convert a 2D grayscale image into a list of ASCII lines.

    Parameters:
    - gray: 2D numpy array with values in 0..255
    - density_level: 'low' | 'medium' | 'high'
    - mode: 'normal'|'edge'|'high-contrast' (affects optional inversion)
    """
    if gray is None or gray.size == 0:
        return []

    density = DENSITIES.get(density_level, DENSITIES["medium"])
    n_chars = len(density)

    # Ensure dtype uint8
    arr = gray.astype('uint8')

    # Edge mode: invert intensities so that detected edges map to "dense" characters.
    if mode == "edge":
        arr = 255 - arr

    # Optional: use mask to highlight the person and remove background
    # If highlight is True and mask provided, map masked region to digits and background to spaces.
    if highlight and mask is not None:
        # digit density: dark->'9' .. light->'0' so darker areas are larger digits
        digits = "9876543210"
        nd = len(digits)
        normalized = (arr.astype('float32') / 255.0) * (nd - 1)
        indices = normalized.round().astype('int32').clip(0, nd - 1)
        lines = []
        for y in range(arr.shape[0]):
            row_chars = []
            for x in range(arr.shape[1]):
                if mask[y, x]:
                    row_chars.append(digits[int(indices[y, x])])
                else:
                    row_chars.append(' ')  # remove background
            lines.append(''.join(row_chars))
        return lines

    # Digitify mode: bias mapping to darker pixels and reduce characters for bright areas
    if digitify:
        # Apply gamma to bias towards darks: out = (pixel/255) ** gamma
        normf = (arr.astype('float32') / 255.0)
        biased = np.power(normf, gamma)
        # Map biased intensities to digits for dark regions and to space for very bright
        lines = []
        digits = "9876543210"
        nd = len(digits)
        for y in range(arr.shape[0]):
            row_chars = []
            for x in range(arr.shape[1]):
                p = arr[y, x]
                # If a mask is provided, prefer showing digits only on the masked subject
                if mask is not None:
                    if mask[y, x]:
                        idx = int((biased[y, x]) * (nd - 1) + 0.5)
                        idx = max(0, min(nd - 1, idx))
                        row_chars.append(digits[idx])
                    else:
                        # background: show a subtle dot for mid-dark, space for bright
                        if p < (bg_threshold - 20):
                            row_chars.append('.')
                        else:
                            row_chars.append(' ')
                else:
                    if p >= bg_threshold:
                        row_chars.append(' ')
                    else:
                        idx = int((biased[y, x]) * (nd - 1) + 0.5)
                        idx = max(0, min(nd - 1, idx))
                        row_chars.append(digits[idx])
            lines.append(''.join(row_chars))
        return lines

    # Default mapping for when no highlighting requested
    normalized = (arr.astype('float32') / 255.0) * (n_chars - 1)
    indices = normalized.round().astype('int32')
    indices = indices.clip(0, n_chars - 1)

    lines: List[str] = []
    for row in indices:
        line = ''.join(density[int(idx)] for idx in row)
        lines.append(line)

    return lines
