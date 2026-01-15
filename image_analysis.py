"""image_analysis.py

Face detection and basic brightness/contrast statistics.
"""
from __future__ import annotations

import numpy as np
from typing import List, Tuple

try:
    import cv2
    HAS_CV2 = True
except Exception:
    cv2 = None  # type: ignore
    HAS_CV2 = False


def analyze_brightness_contrast(gray: np.ndarray) -> dict:
    """Return simple statistics: mean and standard deviation of pixel intensities.

    Mean approximates brightness; stddev approximates contrast.
    """
    if gray is None or gray.size == 0:
        return {"mean": 0.0, "std": 0.0}
    mean = float(np.mean(gray))
    std = float(np.std(gray))
    return {"mean": mean, "std": std}


def detect_faces(image: np.ndarray, scaleFactor: float = 1.1, minNeighbors: int = 5) -> List[Tuple[int, int, int, int]]:
    """Detect faces using OpenCV Haar Cascade when available.

    If OpenCV is not installed, this function returns an empty list and does not raise.
    This keeps the ASCII pipeline usable in constrained environments.
    """
    if image is None or image.size == 0:
        return []

    if not HAS_CV2:
        # OpenCV not available: skip face detection but continue gracefully.
        return []

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=scaleFactor, minNeighbors=minNeighbors)
    return [tuple(map(int, f)) for f in faces]


def create_person_mask(image: np.ndarray, gray: np.ndarray, edge_img: np.ndarray | None = None) -> np.ndarray:
    """Create a binary mask for the person in the image.

    Strategy:
    - If OpenCV is available and faces are detected, expand face boxes to cover the torso
      and form a mask covering the person.
    - Otherwise, use an edge-based segmentation heuristic: threshold edges/gradient,
      morphological closing, then pick the component closest to image center.

    Returns boolean mask (ndarray of dtype bool) same HxW as input.
    """
    h, w = gray.shape[:2]
    mask = np.zeros((h, w), dtype=bool)

    # Try face-based masking when available
    if HAS_CV2:
        faces = detect_faces(image)
        if faces:
            for (x, y, fw, fh) in faces:
                # Expand box: widen and extend downward to include upper body
                ex = int(fw * 0.9)
                ey = int(fh * 2.8)
                cx = x + fw // 2
                cy = y + fh // 2
                x1 = max(0, cx - ex)
                x2 = min(w, cx + ex)
                y1 = max(0, y - int(fh * 0.3))
                y2 = min(h, y1 + ey)
                mask[y1:y2, x1:x2] = True
            return mask

    # Edge-based heuristic fallback
    if edge_img is None:
        # compute a simple gradient magnitude if no edge image provided
        arr = gray.astype('float32')
        gy, gx = np.gradient(arr)
        mag = np.hypot(gx, gy)
        edge_norm = (mag / (mag.max() + 1e-9)) * 255.0
    else:
        edge_norm = edge_img.astype('float32')

    # Strong edges correspond to object boundaries; invert so object interior is bright
    inv = 255.0 - edge_norm

    # Threshold using mean + k*std to pick prominent regions
    t = inv.mean() + 0.25 * inv.std()
    bw = (inv > t).astype('uint8')

    # Morphological closing to fill holes.
    # Prefer scipy.ndimage; fall back to OpenCV if available; otherwise use a simple center-box.
    try:
        from scipy import ndimage as ndi  # type: ignore

        bw = ndi.binary_closing(bw, structure=np.ones((5, 5))).astype('uint8')
        bw = ndi.binary_fill_holes(bw).astype('uint8')

        # Label connected components and pick the one whose centroid is closest to image center
        labeled, ncomp = ndi.label(bw)
        if ncomp == 0:
            return mask

        centers = ndi.center_of_mass(bw, labeled, range(1, ncomp + 1))
        cx, cy = w / 2.0, h / 2.0
        best_idx = 0
        best_dist = float('inf')
        for i, (y_c, x_c) in enumerate(centers, start=1):
            if x_c is None:
                continue
            d = (x_c - cx) ** 2 + (y_c - cy) ** 2
            if d < best_dist:
                best_dist = d
                best_idx = i

        mask = (labeled == best_idx)
        return mask
    except Exception:
        # scipy not available; try OpenCV connected components
        if HAS_CV2:
            _bw = (bw > 0).astype('uint8') * 255
            # find contours and pick the largest by area near center
            contours, _ = cv2.findContours(_bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                cx_img, cy_img = w / 2.0, h / 2.0
                best = None
                best_score = float('inf')
                for cnt in contours:
                    M = cv2.moments(cnt)
                    if M.get('m00', 0) == 0:
                        continue
                    cx_cnt = M['m10'] / M['m00']
                    cy_cnt = M['m01'] / M['m00']
                    area = cv2.contourArea(cnt)
                    score = ((cx_cnt - cx_img) ** 2 + (cy_cnt - cy_img) ** 2) / (area + 1e-9)
                    if score < best_score:
                        best_score = score
                        best = cnt
                if best is not None:
                    comp_mask = np.zeros((h, w), dtype='uint8')
                    cv2.drawContours(comp_mask, [best], -1, color=255, thickness=-1)
                    return comp_mask.astype(bool)

        # As a last resort, return a center rectangle covering a large portion of the image
        x1 = int(w * 0.15)
        x2 = int(w * 0.85)
        y1 = int(h * 0.05)
        y2 = int(h * 0.95)
        mask[y1:y2, x1:x2] = True
        return mask
