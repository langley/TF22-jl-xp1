"""Draw the detected windows over the ORIGINAL images and save a contact sheet.

Usage: python scripts/draw_windows.py --input data/crop-xp --output output/figures
Reads only *_0001.jpg (originals). Writes windows_overlay.png to --output.
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from tf22.windows import find_windows  # noqa: E402

CROP = (450, 850, 1350, 2000)  # x0, y0, x1, y1: region holding both cards
SCALE = 0.5
COLS = 5


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    os.makedirs(args.output, exist_ok=True)
    x0, y0, x1, y1 = CROP
    tiles = []
    for f in sorted(glob.glob(os.path.join(args.input, "*_0001.jpg"))):
        name = os.path.basename(f)[:-9].replace("TF22-", "")
        img = cv2.imread(f)
        for cx, cy, r in find_windows(img[:, :, ::-1]):
            cv2.circle(img, (int(round(cx)), int(round(cy))), int(round(r)), (0, 0, 255), 2, cv2.LINE_AA)
        t = cv2.resize(img[y0:y1, x0:x1], None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        cv2.putText(t, name, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(t)
    while len(tiles) % COLS:
        tiles.append(np.full_like(tiles[0], 128))
    rows = [np.hstack(tiles[i:i + COLS]) for i in range(0, len(tiles), COLS)]
    out = os.path.join(args.output, "windows_overlay.png")
    cv2.imwrite(out, np.vstack(rows))
    print("wrote", out)


if __name__ == "__main__":
    main()
