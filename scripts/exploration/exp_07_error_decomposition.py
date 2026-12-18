import sys, glob, os
sys.path.insert(0, 'src')
import cv2, numpy as np
from scipy import ndimage as ndi
from tf22.windows import find_windows
from tf22.bands import detect_bands, crop_window, circle_mask, rotate
from tf22.whiten import whiten_mask
d1 = lambda m: ndi.binary_dilation(m, iterations=1)
def true_bands(a, e, win, det):
    crop, c, _ = crop_window(a, win); ce, _, _ = crop_window(e, win)
    diff = np.abs(crop.astype(int) - ce.astype(int)).max(axis=2)
    C = circle_mask(crop.shape, c, win[2])
    w = ((diff > 30) & (C > 0)).astype(np.float32)
    wr, cr = rotate(w, det['angle'], c), rotate(C, det['angle'], c)
    ch = cr.sum(1); fr = np.where(ch >= 20, wr.sum(1) / np.maximum(ch, 1), 0)
    lab, n = ndi.label(fr > 0.5); out = []
    for k in range(1, n + 1):
        ys = np.where(lab == k)[0]; out.append((float(ys.mean()), float(ys.min()), float(ys.max()) + 1))
    return out
def runs(m, axis):
    out = []
    for row in (m if axis == 1 else m.T):
        lab, n = ndi.label(row)
        if n: out.extend(ndi.sum(row, lab, range(1, n + 1)))
    return out
variants = ['A det bands + thr', 'B true bands + thr', 'C det bands, whole rows', 'D true bands, whole rows',
            'E det bands + thr + hclose9', 'F true bands + thr + hclose9']
cnt = {v: np.zeros(5) for v in variants}
geo = {k: dict(h=[], v=[], n=[]) for k in ['true'] + variants[:1] + variants[4:5]}
for f in sorted(glob.glob('data/crop-xp/*_0001.jpg')):
    ef = f.replace('.jpg', '_edit.jpg')
    if not os.path.exists(ef): continue
    a = cv2.imread(f)[:, :, ::-1]; e = cv2.imread(ef)[:, :, ::-1]
    diff = np.abs(a.astype(int) - e.astype(int)).max(axis=2)
    for win in find_windows(a):
        det = detect_bands(a, win); det_t = dict(det, bands=true_bands(a, e, win, det))
        cx, cy, r = win; x0, x1, y0, y1 = int(cx-r)-12, int(cx+r)+13, int(cy-r)-12, int(cy+r)+13
        yy, xx = np.mgrid[y0:y1, x0:x1]
        T = (diff[y0:y1, x0:x1] > 30) & (((xx-cx)**2 + (yy-cy)**2) <= (r+2)**2)
        wm = lambda dd, thr: whiten_mask(a, win, dd, thr=thr, expand=0)[y0:y1, x0:x1]
        hc = lambda P: ndi.binary_closing(np.pad(P, ((0, 0), (5, 5))), structure=np.ones((1, 9)))[:, 5:-5]
        P = {variants[0]: wm(det, 22), variants[1]: wm(det_t, 22), variants[2]: wm(det, 1e9), variants[3]: wm(det_t, 1e9)}
        P[variants[4]] = hc(P[variants[0]]); P[variants[5]] = hc(P[variants[1]])
        for v in variants:
            p = P[v]; cnt[v] += [(p & T).sum(), p.sum(), T.sum(), (p & d1(T)).sum(), (T & d1(p)).sum()]
        for k, m in (('true', T), (variants[0], P[variants[0]]), (variants[4], P[variants[4]])):
            geo[k]['h'] += runs(m, 1); geo[k]['v'] += runs(m, 0); geo[k]['n'].append(ndi.label(m)[1])
def sc(c):
    tp, n, t, pt, rt = c; p, r, a, b = tp/max(n,1), tp/max(t,1), pt/max(n,1), rt/max(t,1)
    return p, r, 2*p*r/(p+r), 2*a*b/(a+b)
print(f'{"variant":32s} P     R     F1    F1tol')
for v in variants: print(f'{v:32s} %.3f %.3f %.3f %.3f' % sc(cnt[v]))
print('\nstroke geometry (mean horizontal run px | mean vertical run px | components per window)')
for k, g in geo.items(): print(f'{k:32s} {np.mean(g["h"]):5.1f} {np.mean(g["v"]):5.2f} {np.mean(g["n"]):6.1f}')
