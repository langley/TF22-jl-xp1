import sys, glob, os
sys.path.insert(0, 'src')
import cv2, numpy as np
from scipy import ndimage as ndi
from tf22.windows import find_windows
from tf22.bands import detect_bands
from tf22.whiten import whiten_mask, whiten_mask_local
d = lambda m: ndi.binary_dilation(m, iterations=1)
acc = {'previous': np.zeros(5), 'shadow-based': np.zeros(5)}
for f in sorted(glob.glob('data/crop-xp/*_0001.jpg')):
    ef = f.replace('.jpg', '_edit.jpg')
    if not os.path.exists(ef): continue
    a = cv2.imread(f)[:, :, ::-1]; e = cv2.imread(ef)[:, :, ::-1]
    diff = np.abs(a.astype(int) - e.astype(int)).max(axis=2)
    for win in find_windows(a):
        det = detect_bands(a, win); cx, cy, r = win
        x0, x1, y0, y1 = int(cx-r)-12, int(cx+r)+13, int(cy-r)-12, int(cy+r)+13
        yy, xx = np.mgrid[y0:y1, x0:x1]
        T = (diff[y0:y1, x0:x1] > 30) & (((xx-cx)**2 + (yy-cy)**2) <= (r+2)**2)
        for k, P in (('previous', whiten_mask(a, win, det, thr=22, expand=0)), ('shadow-based', whiten_mask_local(a, win, det, h=1, delta=0, shadow_min=225))):
            P = P[y0:y1, x0:x1]
            acc[k] += [(P & T).sum(), P.sum(), T.sum(), (P & d(T)).sum(), (T & d(P)).sum()]
for k, (tp, n, t, pt, rt) in acc.items():
    p, r, pe, re = tp/n, tp/t, pt/n, rt/t
    print(f'{k:13s} strict P={p:.3f} R={r:.3f} F1={2*p*r/(p+r):.3f} | tolerant P={pe:.3f} R={re:.3f} F1={2*pe*re/(pe+re):.3f}')
