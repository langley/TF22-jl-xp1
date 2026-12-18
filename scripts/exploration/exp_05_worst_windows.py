import sys, glob, os
sys.path.insert(0, 'src')
import cv2, numpy as np
from scipy import ndimage as ndi
from tf22.windows import find_windows
from tf22.bands import detect_bands, crop_window
from tf22.whiten import whiten_mask, apply_whiten
res = []
for f in sorted(glob.glob('data/crop-xp/*_0001.jpg')):
    ef = f.replace('.jpg', '_edit.jpg')
    if not os.path.exists(ef): continue
    a = cv2.imread(f)[:, :, ::-1]; e = cv2.imread(ef)[:, :, ::-1]
    diff = np.abs(a.astype(int) - e.astype(int)).max(axis=2)
    for k, win in enumerate(find_windows(a)):
        det = detect_bands(a, win)
        P = whiten_mask(a, win, det, thr=22, expand=0, r_pad=0)
        yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]
        T = (diff > 30) & (((xx - win[0]) ** 2 + (yy - win[1]) ** 2) <= (win[2] + 2) ** 2)
        d = lambda m: ndi.binary_dilation(m, iterations=1)
        tp = (P & T).sum(); p = tp / max(P.sum(), 1); r = tp / max(T.sum(), 1)
        pt = (P & d(T)).sum() / max(P.sum(), 1); rt = (T & d(P)).sum() / max(T.sum(), 1)
        res.append(dict(n=os.path.basename(f)[5:-9], k=k, a=a, e=e, win=win, P=P, T=T, det=det,
                        p=p, r=r, f=2*p*r/max(p+r,1e-9), ft=2*pt*rt/max(pt+rt,1e-9), frac=T.sum()/(np.pi*win[2]**2),
                        pf=P.sum()/(np.pi*win[2]**2)))
res.sort(key=lambda x: x['ft'])
print('worst by tolerant F1 | name win  F1tol F1strict  P R  truefrac predfrac  tilt nbands')
for x in res[:8]:
    print(f"{x['n']:24s} {x['k']} {x['ft']:.3f} {x['f']:.3f}  {x['p']:.2f} {x['r']:.2f}  {x['frac']:.2f} {x['pf']:.2f}  {x['det']['angle']:+.1f}{'*' if x['det']['at_limit'] else ''} {len(x['det']['bands'])}")
print('best:', [(x['n'], x['k'], round(x['ft'], 3)) for x in res[-3:]])
fts = np.array([x['ft'] for x in res]); print('F1tol per-window: median %.3f p10 %.3f' % (np.median(fts), np.percentile(fts, 10)))
tiles = []
for x in res[:4]:
    win = x['win']; row = []
    for im in (x['a'], apply_whiten(x['a'], x['P']), x['e']):
        c, _, _ = crop_window(im, (win[0], win[1], win[2] + 8), pad=0)
        row.append(cv2.resize(c, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
    t = np.hstack(row); cv2.putText(t, f"{x['n']} w{x['k']} F1tol={x['ft']:.2f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1)
    tiles.append(t)
W = max(t.shape[1] for t in tiles)
tiles = [np.pad(t, ((0, 0), (0, W - t.shape[1]), (0, 0)), constant_values=128) for t in tiles]
cv2.imwrite(f'{os.environ["S"]}/worst.png', np.vstack(tiles)[:, :, ::-1])
