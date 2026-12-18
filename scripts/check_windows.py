"""Compare windows found from the ORIGINAL image with windows inferred from the edit.

Usage: python scripts/check_windows.py --input data/crop-xp --output output/tables
Reads only *_0001.jpg / *_0001_edit.jpg; writes a CSV to --output.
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
from tf22.windows import find_windows  # noqa: E402


def windows_from_edit(a, b):
    diff = np.abs(a.astype(int) - b.astype(int)).max(axis=2)
    m = ndi.binary_dilation(diff > 30, iterations=12)
    lab, n = ndi.label(m)
    sizes = ndi.sum(m, lab, range(1, n + 1))
    out = []
    for i in np.argsort(sizes)[::-1][:2]:
        ys, xs = np.where(lab == i + 1)
        (cx, cy), r = cv2.minEnclosingCircle(np.stack([xs, ys], 1).astype(np.float32))
        out.append((cx, cy, r - 12))
    return sorted(out, key=lambda w: w[1])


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
        det = find_windows(a)
        ref = windows_from_edit(a, cv2.imread(edit)[:, :, ::-1]) if os.path.exists(edit) else []
        for k, w in enumerate(det):
            r = ref[k] if k < len(ref) else (np.nan,) * 3
            rows.append([name, k, *(round(v, 1) for v in w), *(round(v, 1) for v in r),
                         round(float(np.hypot(w[0] - r[0], w[1] - r[1])), 1), round(w[2] - r[2], 1)])
        if len(det) != 2:
            rows.append([name, "WARN", f"found {len(det)} windows"])
    hdr = ["name", "win", "cx", "cy", "r", "ref_cx", "ref_cy", "ref_r", "center_err", "r_err"]
    path = os.path.join(args.output, "windows_check.csv")
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([hdr] + rows)
    for r in rows:
        print(*r)
    errs = [r[8] for r in rows if len(r) == 10 and not np.isnan(r[8])]
    if errs:
        print(f"\ncenter error px: mean {np.mean(errs):.1f} max {np.max(errs):.1f}; wrote {path}")


if __name__ == "__main__":
    main()
