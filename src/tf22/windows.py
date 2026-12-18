"""Locate the two circular windows (filled with pine needles) in a card scan.

Uses only the original image: needles are green, windows are compact discs, while
needle tips sticking out of the cards are thin and are removed by a large opening.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi


def green_mask(rgb: np.ndarray, thr: float = 15.0) -> np.ndarray:
    """Boolean mask of green-ish pixels (G clearly above both R and B)."""
    a = rgb.astype(np.int16)
    g = a[:, :, 1] - np.maximum(a[:, :, 0], a[:, :, 2])
    return g > thr


def find_windows(rgb: np.ndarray, min_area: int = 5000, n: int = 2,
                 min_roundness: float = 0.85, r_min: float = 40.0, r_max: float = 72.0):
    """Return up to `n` windows as (cx, cy, r), sorted top to bottom.

    r is the equivalent-area radius of the filled green disc. Candidates must be round
    (area / enclosing-circle area >= min_roundness) with radius in [r_min, r_max].
    """
    m = green_mask(rgb).astype(np.uint8)
    # fill the thin pale gaps between needles so a window becomes one solid disc
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    m = ndi.binary_fill_holes(m).astype(np.uint8)
    # remove thin protruding needles / blades
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    lab, k = ndi.label(m)
    if k == 0:
        return []
    areas = ndi.sum(m, lab, range(1, k + 1))
    cands = []
    for i in np.argsort(areas)[::-1]:
        if areas[i] < min_area:
            break
        ys, xs = np.where(lab == i + 1)
        r_eq = float(np.sqrt(areas[i] / np.pi))
        (_, _), r_enc = cv2.minEnclosingCircle(np.stack([xs, ys], 1).astype(np.float32))
        roundness = float(areas[i] / (np.pi * r_enc ** 2))  # 1.0 for a perfect disc
        # reject ragged bundles of needles: must be round and a plausible window size
        if roundness >= min_roundness and r_min <= r_eq <= r_max:
            cands.append((roundness, float(xs.mean()), float(ys.mean()), r_eq))
    cands = sorted(cands, reverse=True)[:n]  # most round first
    return sorted(((cx, cy, r) for _, cx, cy, r in cands), key=lambda w: w[1])
