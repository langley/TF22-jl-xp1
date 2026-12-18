"""Score gap bands detected from the ORIGINAL against bands visible in the edit.

Usage: python scripts/eval_bands.py --input data/crop-xp --output output/tables
Reads *_0001.jpg and *_0001_edit.jpg; writes bands_eval.csv (one row per window).
"""
import argparse
import csv
import glob
import os
import sys

import cv2
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from tf22.bands import circle_mask, crop_window, detect_bands, rotate  # noqa: E402
from tf22.windows import find_windows  # noqa: E402

TOL = 2.0  # px: band centers within this distance count as a match


def true_bands(edit_rgb, orig_rgb, det):
    """Gap bands from the edit: rows (after leveling) where >50% of the chord was whitened."""
    win = (det["origin"][0] + det["center"][0], det["origin"][1] + det["center"][1], det["r"])
    a, _, _ = crop_window(orig_rgb, win)
    b, _, _ = crop_window(edit_rgb, win)
    diff = np.abs(a.astype(int) - b.astype(int)).max(axis=2)
    mask = circle_mask(a.shape, det["center"], det["r"])
    w = ((diff > 30) & (mask > 0)).astype(np.float32)
    wr, cr = rotate(w, det["angle"], det["center"]), rotate(mask, det["angle"], det["center"])
    chord = cr.sum(1)
    frac = np.where(chord >= 20, wr.sum(1) / np.maximum(chord, 1), 0)
    lab, n = ndi.label(frac > 0.5)
    out = []
    for k in range(1, n + 1):
        ys = np.where(lab == k)[0]
        out.append((float(ys.mean()), float(ys.min()), float(ys.max()) + 1))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    os.makedirs(args.output, exist_ok=True)
    rows = []
    for orig in sorted(glob.glob(os.path.join(args.input, "*_0001.jpg"))):
        edit = orig.replace(".jpg", "_edit.jpg")
        name = os.path.basename(orig)[:-9]
        a = cv2.imread(orig)[:, :, ::-1]
        e = cv2.imread(edit)[:, :, ::-1] if os.path.exists(edit) else None
        for k, win in enumerate(find_windows(a)):
            det = detect_bands(a, win)
            row = [name, k, round(det["angle"], 1), int(det["at_limit"]), len(det["bands"])]
            if e is not None:
                tb = true_bands(e, a, det)
                pc = [b[0] for b in det["bands"]]
                used, tp = set(), 0
                for c in pc:
                    m = [j for j, t in enumerate(tb) if abs(t[0] - c) <= TOL and j not in used]
                    if m:
                        used.add(m[0]); tp += 1
                row += [len(tb), tp, len(pc) - tp, len(tb) - len(used)]
            rows.append(row)
    hdr = ["name", "win", "tilt_deg", "at_limit", "n_pred", "n_true", "tp", "fp", "fn"]
    path = os.path.join(args.output, "bands_eval.csv")
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([hdr] + rows)
    scored = [r for r in rows if len(r) == 9]
    tp, fp, fn = (sum(r[i] for r in scored) for i in (6, 7, 8))
    print(f"windows scored: {len(scored)} | tilt at search limit: {sum(r[3] for r in rows)}")
    print(f"tilt deg: mean {np.mean([r[2] for r in rows]):.2f}, min {min(r[2] for r in rows)}, max {max(r[2] for r in rows)}")
    print(f"bands: tp {tp} fp {fp} fn {fn} | precision {tp / max(tp + fp, 1):.3f} recall {tp / max(tp + fn, 1):.3f}")
    worst = sorted(scored, key=lambda r: -(r[7] + r[8]))[:5]
    print("worst windows (name win fp fn):", [(r[0][5:], r[1], r[7], r[8]) for r in worst])
    print("wrote", path)


if __name__ == "__main__":
    main()
