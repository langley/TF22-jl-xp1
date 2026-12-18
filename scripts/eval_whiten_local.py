"""Shadow-removal prototype: grid-evaluate against the real edits and write results to look at.

Usage: python scripts/eval_whiten_local.py --input data/crop-xp --output output
Reads *_0001.jpg and *_0001_edit.jpg only (edit used for scoring and for side-by-side views).
Writes:
  output/tables/whiten_local_grid.csv
  output/processed/<name>_pred.png   full-size predicted image (best setting), all 20 originals
  output/compare/<name>_compare.png  per window: original | prediction | real edit (when it exists), 3x zoom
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
from tf22.bands import crop_window, detect_bands  # noqa: E402
from tf22.whiten import apply_whiten, whiten_mask, whiten_mask_local  # noqa: E402
from tf22.windows import find_windows  # noqa: E402

GRID = dict(h=[0, 1, 2], delta=[0, 5, 10, 15, 20], shadow_min=[225, 256])  # 256 = shadow test off


def dil(m):
    return ndi.binary_dilation(m, iterations=1)


def sc(c):
    tp, n, t, pt, rt = c
    p, r, a, b = tp / max(n, 1), tp / max(t, 1), pt / max(n, 1), rt / max(t, 1)
    return dict(P=p, R=r, F1=2 * p * r / max(p + r, 1e-9), F1tol=2 * a * b / max(a + b, 1e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    for sub in ("tables", "processed", "compare"):
        os.makedirs(os.path.join(args.output, sub), exist_ok=True)
    items, W = [], []
    for f in sorted(glob.glob(os.path.join(args.input, "*_0001.jpg"))):
        ef = f.replace(".jpg", "_edit.jpg")
        name = os.path.basename(f)[:-9]
        a = cv2.imread(f)[:, :, ::-1]
        e = cv2.imread(ef)[:, :, ::-1] if os.path.exists(ef) else None
        diff = np.abs(a.astype(int) - e.astype(int)).max(axis=2) if e is not None else None
        wins = []
        for win in find_windows(a):
            det = detect_bands(a, win)
            cx, cy, r = win
            box = (int(cx - r) - 12, int(cx + r) + 13, int(cy - r) - 12, int(cy + r) + 13)
            T = None
            if diff is not None:
                x0, x1, y0, y1 = box
                yy, xx = np.mgrid[y0:y1, x0:x1]
                T = (diff[y0:y1, x0:x1] > 30) & (((xx - cx) ** 2 + (yy - cy) ** 2) <= (r + 2) ** 2)
                W.append(dict(img=name, a=a, win=win, det=det, T=T, box=box))
            wins.append((win, det))
        items.append((name, a, e, wins))

    def counts(w, P):
        x0, x1, y0, y1 = w["box"]
        P, T = P[y0:y1, x0:x1], w["T"]
        return np.array([(P & T).sum(), P.sum(), T.sum(), (P & dil(T)).sum(), (T & dil(P)).sum()], float)

    base = sum(counts(w, whiten_mask(w["a"], w["win"], w["det"], thr=22, expand=0)) for w in W)
    print("previous method (global thr=22, bands as detected):", {k: round(v, 3) for k, v in sc(base).items()})
    combos = list(itertools.product(GRID["h"], GRID["delta"], GRID["shadow_min"]))
    C = np.zeros((len(combos), len(W), 5))
    for i, (h, dl, sm) in enumerate(combos):
        for j, w in enumerate(W):
            C[i, j] = counts(w, whiten_mask_local(w["a"], w["win"], w["det"], h=h, delta=dl, shadow_min=sm))
    res = [dict(h=h, delta=dl, shadow_min=sm, **sc(C[i].sum(0))) for i, (h, dl, sm) in enumerate(combos)]
    with open(os.path.join(args.output, "tables", "whiten_local_grid.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(res[0])); wr.writeheader(); wr.writerows(res)
    order = sorted(range(len(res)), key=lambda i: -res[i]["F1tol"])
    fmt = lambda r: " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items())
    print("\nshadow-based, top 5 by F1tol (in-sample):")
    for i in order[:5]:
        print(" ", fmt(res[i]))
    best_strict = max(range(len(res)), key=lambda i: res[i]["F1"])
    print("  best by strict F1:", fmt(res[best_strict]))
    # Domain rule (from the user): no shadow -> no whitening, so the written results always use the shadow test.
    cand = [i for i in range(len(combos)) if combos[i][2] == 225]
    imgs = sorted({w["img"] for w in W})
    tot = np.zeros(5)
    for g in imgs:
        held = np.array([w["img"] == g for w in W])
        i = max(cand, key=lambda ii: sc(C[ii][~held].sum(0))["F1tol"])
        tot += C[i][held].sum(0)
    print("leave-one-image-out (shadow test on):", {k: round(v, 3) for k, v in sc(tot).items()})
    h, dl, sm = combos[[i for i in order if i in cand][0]]
    print("best in-sample with shadow test:", fmt(res[combos.index((h, dl, sm))]))
    print("\nwriting results with best setting:", dict(h=h, delta=dl, shadow_min=sm))
    for name, a, e, wins in items:
        m = np.zeros(a.shape[:2], bool)
        rows = []
        for win, det in wins:
            wm = whiten_mask_local(a, win, det, h=h, delta=dl, shadow_min=sm)
            m |= wm
            panels = []
            for im in (a, apply_whiten(a, wm)) + ((e,) if e is not None else ()):
                c, _, _ = crop_window(im, (win[0], win[1], win[2] + 8), pad=0)
                panels.append(cv2.resize(c, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
            rows.append(np.hstack(panels))
        cv2.imwrite(os.path.join(args.output, "processed", name + "_pred.png"), apply_whiten(a, m)[:, :, ::-1])
        Wd = max(r.shape[1] for r in rows)
        rows = [np.pad(r, ((0, 0), (0, Wd - r.shape[1]), (0, 0)), constant_values=128) for r in rows]
        sheet = np.vstack(rows)
        label = "original | prediction | real edit" if e is not None else "original | prediction (no real edit exists)"
        cv2.putText(sheet, f"{name}   {label}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(args.output, "compare", name + "_compare.png"), sheet[:, :, ::-1])
    print("wrote tables/whiten_local_grid.csv, processed/*_pred.png, compare/*_compare.png")


if __name__ == "__main__":
    main()
