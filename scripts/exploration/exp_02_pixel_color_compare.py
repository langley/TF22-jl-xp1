import sys, glob, os
import numpy as np, cv2
from scipy import ndimage as ndi
d = sys.argv[1]
rows = []; feats = {}
for e in sorted(glob.glob(os.path.join(d, '*_edit.jpg'))):
    o = e.replace('_edit', '')
    A = cv2.imread(o)[:, :, ::-1]; B = cv2.imread(e)[:, :, ::-1]
    D = np.abs(A.astype(int) - B.astype(int)).max(axis=2) > 30
    M = ndi.binary_dilation(D, iterations=12)
    lab, n = ndi.label(M)
    sizes = ndi.sum(M, lab, range(1, n + 1))
    top = np.argsort(sizes)[::-1][:2]
    name = os.path.basename(e)[:-14]
    hsv = cv2.cvtColor(np.ascontiguousarray(A), cv2.COLOR_RGB2HSV).astype(int)  # H 0-179
    for k, i in enumerate(top):
        ys, xs = np.where(lab == i + 1)
        pts = np.stack([xs, ys], 1).astype(np.float32)
        (cx, cy), r = cv2.minEnclosingCircle(pts)
        r -= 12  # undo dilation
        yy, xx = np.ogrid[:A.shape[0], :A.shape[1]]
        C = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
        W = (B.min(axis=2) >= 240) & C            # pixels whitened in the edit
        # whitened = was not already white in the original
        G = C & ~W
        for lbl, m in (('white', W), ('keep', G)):
            feats.setdefault(lbl, []).append(np.concatenate([A[m].astype(int), hsv[m]], 1))
        rows.append((name, 'XY'[k] if cy < 1400 else 'Y', int(cx), int(cy), round(r, 1), C.sum(), W.sum(), round(W.sum() / C.sum(), 3)))
print('name  win  cx cy r area whitened frac')
for r in rows: print(*r)
names = ['R', 'G', 'B', 'H', 'S', 'V']
for lbl in ('white', 'keep'):
    F = np.concatenate(feats[lbl]); print('\n', lbl, 'N=', len(F))
    for j, nm in enumerate(names):
        print(' ', nm, 'p1/p50/p99:', np.percentile(F[:, j], [1, 50, 99]).round(0))
# best single-feature threshold (accuracy) over original pixels
Fw = np.concatenate(feats['white']); Fk = np.concatenate(feats['keep'])
y = np.r_[np.ones(len(Fw)), np.zeros(len(Fk))]; F = np.r_[Fw, Fk]
print()
def best(x, hi_is_white):
    ts = np.percentile(x, np.arange(1, 100, 1)); acc = []
    for t in ts:
        p = (x >= t) if hi_is_white else (x <= t)
        acc.append((p == y).mean())
    i = int(np.argmax(acc)); return round(ts[i], 1), round(acc[i], 4)
print('V  >= t -> white:', best(F[:, 5], True))
print('S  <= t -> white:', best(F[:, 4], False))
print('G-max(R,B) <= t -> white:', best(F[:, 1] - np.maximum(F[:, 0], F[:, 2]), False))
print('R-G >= t -> white:', best(F[:, 0] - F[:, 1], True))
