import sys, glob, os
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
d = sys.argv[1]
for e in sorted(glob.glob(os.path.join(d, '*_edit.jpg'))):
    o = e.replace('_edit', '')
    A = np.asarray(Image.open(o)).astype(int); B = np.asarray(Image.open(e)).astype(int)
    D = np.abs(A - B).max(axis=2) > 30
    D = ndi.binary_closing(D, iterations=6)
    D = ndi.binary_opening(D, iterations=3)
    lab, n = ndi.label(D)
    sizes = ndi.sum(D, lab, range(1, n + 1))
    top = np.argsort(sizes)[::-1][:3]
    out = []
    for i in top:
        ys, xs = np.where(lab == i + 1)
        out.append((int(xs.mean()), int(ys.mean()), int(sizes[i]), int(xs.max() - xs.min()), int(ys.max() - ys.min())))
    print(os.path.basename(e)[:-14], out)
