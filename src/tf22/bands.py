"""Level the pine needles in a window and find the gap bands between them.

Needles run roughly horizontally. Gaps (shadows / background showing between needles)
are thin horizontal bands with low greenness. Works from the original image only.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.signal import find_peaks, peak_widths


def crop_window(img: np.ndarray, win, pad: int = 6):
    """Crop a square around window (cx, cy, r). Returns crop, local (cx, cy), (x0, y0)."""
    cx, cy, r = win
    x0, y0 = int(cx - r) - pad, int(cy - r) - pad
    x1, y1 = int(cx + r) + pad + 1, int(cy + r) + pad + 1
    return img[y0:y1, x0:x1], (cx - x0, cy - y0), (x0, y0)


def circle_mask(shape, center, r) -> np.ndarray:
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return (((xx - center[0]) ** 2 + (yy - center[1]) ** 2) <= r ** 2).astype(np.float32)


def rotate(img: np.ndarray, angle: float, center) -> np.ndarray:
    """Rotate about `center` (angle in degrees, OpenCV convention), zero fill."""
    m = cv2.getRotationMatrix2D(tuple(center), angle, 1.0)
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderValue=0)


def greenness(rgb: np.ndarray) -> np.ndarray:
    a = rgb.astype(np.float32)
    return a[:, :, 1] - np.maximum(a[:, :, 0], a[:, :, 2])


def row_profile(g: np.ndarray, mask: np.ndarray, angle: float, center, min_chord: int = 20):
    """Mean greenness per row after leveling; rows with a short chord are NaN."""
    gr = rotate(g * mask, angle, center)
    cr = rotate(mask, angle, center)
    chord = cr.sum(1)
    ok = chord >= min_chord
    prof = np.where(ok, gr.sum(1) / np.maximum(chord, 1), np.nan)
    return prof, ok


def estimate_tilt(g, mask, center, max_deg: float = 15.0, step: float = 0.5):
    """Angle that maximizes the variance of the row profile (needles aligned with rows)."""
    best_ang, best_var = 0.0, -1.0
    for ang in np.arange(-max_deg, max_deg + 1e-9, step):
        prof, ok = row_profile(g, mask, ang, center)
        v = float(np.nanvar(prof)) if ok.any() else -1.0
        if v > best_var:
            best_ang, best_var = float(ang), v
    return best_ang, abs(best_ang) >= max_deg  # (angle, hit_search_limit)


def detect_bands(rgb: np.ndarray, win, prominence: float = 6.0, max_deg: float = 15.0):
    """Find gap bands in one window of the original image.

    Returns dict: angle, at_limit, bands [(center, lo, hi)] in leveled-crop row coordinates,
    profile, valid, crop origin (x0, y0), local center, and radius.
    """
    crop, center, origin = crop_window(rgb, win)
    r = win[2]
    mask = circle_mask(crop.shape, center, r)
    g = greenness(crop)
    angle, at_limit = estimate_tilt(g, mask, center, max_deg)
    prof, ok = row_profile(g, mask, angle, center)
    p = np.where(ok, prof, np.nanmax(prof))  # treat invalid rows as non-gap
    pk, _ = find_peaks(-p, prominence=prominence)
    bands = []
    if len(pk):
        w, _, lo, hi = peak_widths(-p, pk, rel_height=0.5)
        bands = [(float(q), float(a), float(b)) for q, a, b in zip(pk, lo, hi)]
    return dict(angle=angle, at_limit=at_limit, bands=bands, profile=prof, valid=ok,
                origin=origin, center=center, r=r)
