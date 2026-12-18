"""Whiten the gaps between pine needles inside a window (first prototype).

Inside the detected gap bands (see bands.py) pixels that are not green enough are set
to white. Works on the original image only.
"""
from __future__ import annotations

import cv2
import numpy as np

from .bands import circle_mask, crop_window, greenness, rotate


def whiten_mask(rgb: np.ndarray, win, det: dict, thr: float = 18.0, expand: int = 1,
                L: int = 15, r_pad: float = 0.0) -> np.ndarray:
    """Boolean full-image mask of pixels to whiten for one window.

    win: (cx, cy, r) from windows.find_windows; det: result of bands.detect_bands(rgb, win).
    thr: whiten where horizontally smoothed greenness <= thr.
    expand: rows added above and below each detected band.
    L: horizontal smoothing length (px). r_pad: grow the circle to reach the rim.
    """
    w = (win[0], win[1], win[2] + r_pad)
    crop, center, (x0, y0) = crop_window(rgb, w)
    C = circle_mask(crop.shape, center, w[2])
    g = greenness(crop)
    ang = det["angle"]
    gr, Cr = rotate(g * C, ang, center), rotate(C, ang, center)
    gs = cv2.blur(gr, (L, 1)) / (cv2.blur(Cr, (L, 1)) + 1e-6)
    h = crop.shape[0]
    rows = np.zeros(h, bool)
    for _, lo, hi in det["bands"]:
        rows[max(int(np.floor(lo)) - expand, 0):min(int(np.ceil(hi)) + expand + 1, h)] = True
    leveled = rows[:, None] & (gs <= thr) & (Cr > 0.5)
    back = (rotate(leveled.astype(np.float32), -ang, center) > 0.5) & (C > 0)
    full = np.zeros(rgb.shape[:2], bool)
    full[y0:y0 + back.shape[0], x0:x0 + back.shape[1]] = back
    return full


def whiten_mask_local(rgb: np.ndarray, win, det: dict, h: int = 1, delta: float = 10.0,
                      shadow_min: int = 225, L: int = 15, ref_off: int = 2, ref_rows: int = 3) -> np.ndarray:
    """Remove needle SHADOWS: narrow bands + a local-neighborhood test, no whole-row whitening.

    For each detected gap band, only the rows center-h .. center+h are considered. A pixel there is
    whitened only if (a) it is clearly less green than the needles just above and below the band at the
    same horizontal position (smoothed greenness <= neighbor level - delta), and (b) it is actually a
    shadow, i.e. not already near-white (min(R,G,B) < shadow_min). Gaps with no shadow are left alone.
    """
    crop, center, (x0, y0) = crop_window(rgb, win)
    C = circle_mask(crop.shape, center, win[2])
    g = greenness(crop)
    ang = det["angle"]
    gr, Cr = rotate(g * C, ang, center), rotate(C, ang, center)
    valid = Cr > 0.5
    gs = cv2.blur(gr, (L, 1)) / (cv2.blur(Cr, (L, 1)) + 1e-6)
    hgt, wid = gs.shape
    fallback = float(np.median(gs[valid])) if valid.any() else 0.0
    leveled = np.zeros(gs.shape, bool)
    for q, _, _ in det["bands"]:
        qi = int(round(q))
        r0, r1 = max(qi - h, 0), min(qi + h + 1, hgt)
        num, den = np.zeros(wid), np.zeros(wid)
        for rows in (range(r0 - ref_off - ref_rows, r0 - ref_off), range(r1 + ref_off, r1 + ref_off + ref_rows)):
            rows = [y for y in rows if 0 <= y < hgt]
            if rows:
                num += (gs[rows] * valid[rows]).sum(0)
                den += valid[rows].sum(0)
        ref = np.where(den > 0, num / np.maximum(den, 1), fallback)  # needle level next to this band
        leveled[r0:r1] |= (gs[r0:r1] <= (ref - delta)[None, :]) & valid[r0:r1]
    back = (rotate(leveled.astype(np.float32), -ang, center) > 0.5) & (C > 0)
    back &= crop.min(axis=2) < shadow_min  # no shadow -> nothing to whiten
    full = np.zeros(rgb.shape[:2], bool)
    full[y0:y0 + back.shape[0], x0:x0 + back.shape[1]] = back
    return full


def apply_whiten(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = rgb.copy()
    out[mask] = 255
    return out
