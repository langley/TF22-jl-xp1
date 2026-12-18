import sys, glob, os
sys.path.insert(0, 'src')
import cv2, numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from tf22.windows import find_windows
from tf22.bands import detect_bands, crop_window, circle_mask, greenness
from tf22.whiten import whiten_mask
W = []
for f in sorted(glob.glob('data/crop-xp/*_0001.jpg')):
    ef = f.replace('.jpg', '_edit.jpg')
    if not os.path.exists(ef): continue
    a = cv2.imread(f)[:, :, ::-1]; e = cv2.imread(ef)[:, :, ::-1]
    diff = np.abs(a.astype(int) - e.astype(int)).max(axis=2)
    for k, win in enumerate(find_windows(a)):
        det = detect_bands(a, win)
        cx, cy, r = win; x0, x1, y0, y1 = int(cx-r)-12, int(cx+r)+13, int(cy-r)-12, int(cy+r)+13
        yy, xx = np.mgrid[y0:y1, x0:x1]
        T = (diff[y0:y1, x0:x1] > 30) & (((xx-cx)**2 + (yy-cy)**2) <= (r+2)**2)
        crop, c, _ = crop_window(a, win); C = circle_mask(crop.shape, c, r) > 0
        g = greenness(crop)
        prof, ok = det['profile'], det['valid']
        h = len(prof); near = np.zeros(h, bool); cen = []
        for q, lo, hi in det['bands']:
            near[max(int(lo)-1, 0):min(int(hi)+2, h)] = True; cen.append(min(max(int(round(q)), 0), h-1))
        need = np.nanmedian(prof[ok & ~near]) if (ok & ~near).any() else np.nan
        gap = np.nanmean(prof[cen]) if cen else np.nan
        W.append(dict(img=os.path.basename(f), a=a, win=win, det=det, T=T, box=(x0, x1, y0, y1),
                      need=need, gap=gap, otsu=threshold_otsu(g[C]), gmed=np.median(g[C])))
d = lambda m: ndi.binary_dilation(m, iterations=1)
def counts(w, thr):
    x0, x1, y0, y1 = w['box']
    P = whiten_mask(w['a'], w['win'], w['det'], thr=thr, expand=0)[y0:y1, x0:x1]; T = w['T']
    return np.array([(P & T).sum(), P.sum(), T.sum(), (P & d(T)).sum(), (T & d(P)).sum()], float)
def sc(c):
    tp, n, t, pt, rt = c; p, r, a, b = tp/max(n,1), tp/max(t,1), pt/max(n,1), rt/max(t,1)
    return 2*p*r/max(p+r,1e-9), 2*a*b/max(a+b,1e-9)
rules = {
 'global thr': (np.arange(14, 32, 2.0), lambda w, k: k),
 'k*needle': (np.arange(0.3, 1.01, 0.1), lambda w, k: k * w['need']),
 'gap+k*(needle-gap)': (np.arange(0.2, 0.91, 0.1), lambda w, k: w['gap'] + k * (w['need'] - w['gap'])),
 'k*otsu': (np.arange(0.6, 1.61, 0.1), lambda w, k: k * w['otsu']),
}
imgs = sorted({w['img'] for w in W})
print('windows:', len(W), '| need/gap/otsu medians:', np.nanmedian([w['need'] for w in W]).round(1), np.nanmedian([w['gap'] for w in W]).round(1), np.median([w['otsu'] for w in W]).round(1))
for name, (ks, fn) in rules.items():
    C = np.zeros((len(ks), len(W), 5))
    for i, k in enumerate(ks):
        for j, w in enumerate(W):
            t = fn(w, k); t = 22.0 if not np.isfinite(t) else t
            C[i, j] = counts(w, t)
    allsc = [sc(C[i].sum(0)) for i in range(len(ks))]
    ib = int(np.argmax([s[1] for s in allsc]))
    tot = np.zeros(5)
    for g in imgs:
        held = np.array([w['img'] == g for w in W])
        i = int(np.argmax([sc(C[ii][~held].sum(0))[1] for ii in range(len(ks))]))
        tot += C[i][held].sum(0)
    print(f'{name:20s} best-in-sample k={ks[ib]:.2f} F1/F1tol={allsc[ib][0]:.3f}/{allsc[ib][1]:.3f} | leave-one-image-out F1/F1tol={sc(tot)[0]:.3f}/{sc(tot)[1]:.3f}')
# oracle: best global thr per window
grid = np.arange(10, 36, 2.0); best = []; tot = np.zeros(5)
for w in W:
    cs = [counts(w, t) for t in grid]; i = int(np.argmax([sc(c)[1] for c in cs])); best.append(grid[i]); tot += cs[i]
print(f'ORACLE per-window best thr (not achievable) F1/F1tol={sc(tot)[0]:.3f}/{sc(tot)[1]:.3f}')
best = np.array(best)
for nm in ('need', 'gap', 'otsu', 'gmed'):
    x = np.array([w[nm] for w in W]); m = np.isfinite(x)
    print(f'corr(best thr, {nm}) = {np.corrcoef(best[m], x[m])[0,1]:+.2f}')
print('best thr by image group:', {s: float(np.mean([b for b, w in zip(best, W) if s in w['img']])) for s in ('PIST1', 'PIST2', 'PIST3', 'Ref', 'Trans')})
