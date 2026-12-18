"""Grid-evaluate the whitening prototype against the real edits, then write predictions.

Usage: python scripts/eval_whiten.py --input data/crop-xp --output output
Reads *_0001.jpg and *_0001_edit.jpg only. Writes output/tables/whiten_grid.csv,
output/processed/<name>_pred.png (best setting, all originals incl. the held-out one)
and output/figures/whiten_examples.png.
"""
import argparse
import csv
import glob
import itertools
import os
import sys

import cv2
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from tf22.bands import circle_mask, crop_window, detect_bands, greenness  # noqa: E402
from tf22.whiten import apply_whiten, whiten_mask  # noqa: E402
from tf22.windows import find_windows  # noqa: E402

GRID = dict(thr=[14, 18, 22, 26], expand=[0, 1, 2], r_pad=[0, 2])


def dil(m):
    return ndi.binary_dilation(m, iterations=1)


def counts(P, T):
    return np.array([(P & T).sum(), P.sum(), T.sum(), (P & dil(T)).sum(), (T & dil(P)).sum()], float)


def scores(c):
    tp, np_, nt, ptol, rtol = c
    p, r, pt, rt = tp / max(np_, 1), tp / max(nt, 1), ptol / max(np_, 1), rtol / max(nt, 1)
    return dict(P=p, R=r, F1=2 * p * r / max(p + r, 1e-9), Ptol=pt, Rtol=rt, F1tol=2 * pt * rt / max(pt + rt, 1e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    for sub in ("tables", "processed", "figures"):
        os.makedirs(os.path.join(args.output, sub), exist_ok=True)
    items = []  # (name, rgb, edit_rgb or None, [(win, det, T)])
    for f in sorted(glob.glob(os.path.join(args.input, "*_0001.jpg"))):
        edit = f.replace(".jpg", "_edit.jpg")
        a = cv2.imread(f)[:, :, ::-1]
        e = cv2.imread(edit)[:, :, ::-1] if os.path.exists(edit) else None
        wins = []
        for win in find_windows(a):
            det = detect_bands(a, win)
            T = None
            if e is not None:
                diff = np.abs(a.astype(int) - e.astype(int)).max(axis=2)
                yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]
                circ = ((xx - win[0]) ** 2 + (yy - win[1]) ** 2) <= (win[2] + 2) ** 2
                T = (diff > 30) & circ
            wins.append((win, det, T))
        items.append((os.path.basename(f)[:-9], a, e, wins))
    scored = [(n, a, w) for n, a, e, w in items if e is not None]
    # baseline: plain per-pixel greenness threshold in the circle, no band logic
    base = {}
    for thr in GRID["thr"]:
        c = np.zeros(5)
        for n, a, wins in scored:
            g = greenness(a)
            for win, det, T in wins:
                yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]
                circ = ((xx - win[0]) ** 2 + (yy - win[1]) ** 2) <= (win[2] + 2) ** 2
                c += counts((g <= thr) & circ, T)
        base[thr] = scores(c)
    rows = []
    for thr, expand, r_pad in itertools.product(GRID["thr"], GRID["expand"], GRID["r_pad"]):
        c = np.zeros(5)
        for n, a, wins in scored:
            for win, det, T in wins:
                c += counts(whiten_mask(a, win, det, thr=thr, expand=expand, r_pad=r_pad), T)
        rows.append(dict(thr=thr, expand=expand, r_pad=r_pad, **scores(c)))
    rows.sort(key=lambda r: -r["F1tol"])
    with open(os.path.join(args.output, "tables", "whiten_grid.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    fmt = lambda r: " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items())
    print("BASELINE per-pixel greenness threshold (no bands):")
    for t, s in base.items():
        print("  thr", t, fmt(s))
    print("\nBAND-BASED, top 4 by tolerant F1:")
    for r in rows[:4]:
        print(" ", fmt(r))
    best = rows[0]
    print("\nwriting predictions with best setting:", {k: best[k] for k in ("thr", "expand", "r_pad")})
    for n, a, e, wins in items:
        m = np.zeros(a.shape[:2], bool)
        for win, det, _ in wins:
            m |= whiten_mask(a, win, det, thr=best["thr"], expand=best["expand"], r_pad=best["r_pad"])
        cv2.imwrite(os.path.join(args.output, "processed", n + "_pred.png"), apply_whiten(a, m)[:, :, ::-1])
    # example figure: original | prediction | real edit for 4 windows
    pick = [(0, 1), (7, 0), (12, 1), (17, 0)]
    tiles = []
    for ii, wi in pick:
        n, a, e, wins = items[ii]
        if e is None:
            continue
        win, det, _ = wins[wi]
        m = whiten_mask(a, win, det, thr=best["thr"], expand=best["expand"], r_pad=best["r_pad"])
        pred = apply_whiten(a, m)
        row = []
        for im in (a, pred, e):
            c, _, _ = crop_window(im, (win[0], win[1], win[2] + 8), pad=0)
            row.append(cv2.resize(c, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
        tiles.append(np.hstack(row))
    wmax = max(t.shape[1] for t in tiles)
    tiles = [np.pad(t, ((0, 0), (0, wmax - t.shape[1]), (0, 0)), constant_values=128) for t in tiles]
    cv2.imwrite(os.path.join(args.output, "figures", "whiten_examples.png"), np.vstack(tiles)[:, :, ::-1])
    print("wrote tables/whiten_grid.csv, processed/*_pred.png, figures/whiten_examples.png")


if __name__ == "__main__":
    main()
