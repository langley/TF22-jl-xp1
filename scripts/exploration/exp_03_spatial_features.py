import sys, glob, os
import numpy as np, cv2
from scipy import ndimage as ndi
d = sys.argv[1]
Ls = [1, 15, 31, 61]
data = []  # per window: dict of features, label
for e in sorted(glob.glob(os.path.join(d, '*_edit.jpg'))):
    o = e.replace('_edit', '')
    A = cv2.imread(o)[:, :, ::-1]; B = cv2.imread(e)[:, :, ::-1]
    diff = np.abs(A.astype(int) - B.astype(int)).max(axis=2)
    M = ndi.binary_dilation(diff > 30, iterations=12)
    lab, n = ndi.label(M); sizes = ndi.sum(M, lab, range(1, n + 1))
    for i in np.argsort(sizes)[::-1][:2]:
        ys, xs = np.where(lab == i + 1)
        (cx, cy), r = cv2.minEnclosingCircle(np.stack([xs, ys], 1).astype(np.float32)); r -= 12
        x0, x1, y0, y1 = int(cx - r) - 2, int(cx + r) + 3, int(cy - r) - 2, int(cy + r) + 3
        a = A[y0:y1, x0:x1].astype(np.float32); df = diff[y0:y1, x0:x1]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        C = ((xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2).astype(np.float32)
        hsv = cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        g = a[:, :, 1] - np.maximum(a[:, :, 0], a[:, :, 2]); V = hsv[:, :, 2]; S = hsv[:, :, 1]
        feats = {}
        for L in Ls:
            for nm, f in (('g', g), ('V', V), ('S', S)):
                if L == 1: feats[f'{nm}{L}'] = f; continue
                num = cv2.blur(f * C, (L, 1)); den = cv2.blur(C, (L, 1)) + 1e-6
                feats[f'{nm}{L}'] = num / den
        # vertical-direction smoothing for comparison (needles are horizontal, so should be worse)
        num = cv2.blur(g * C, (1, 31)); den = cv2.blur(C, (1, 31)) + 1e-6; feats['g_vert31'] = num / den
        white = (df > 30) & (C > 0); keep = (df <= 10) & (C > 0)
        sel = white | keep
        data.append((os.path.basename(e)[:-14], {k: v[sel] for k, v in feats.items()}, white[sel], white, C > 0))
y = np.concatenate([w[2] for w in data]).astype(int)
print('pixels:', len(y), 'whitened frac:', round(y.mean(), 3))
def best(x, sign):
    ts = np.percentile(x, np.arange(2, 99, 2)); acc = [((x * sign >= t * sign) == y).mean() for t in ts]
    i = int(np.argmax(acc)); return ts[i], acc[i]
print('\nfeature (whitened if low for g,S ; high for V) -> best global-threshold accuracy')
for k in data[0][1]:
    x = np.concatenate([w[1][k] for w in data]); sign = 1 if k.startswith('V') else -1
    t, a = best(x, sign); print(f'  {k:9s} thr={t:7.1f} acc={a:.4f}')
# per-image best threshold for g31 (does one threshold per image do better?)
print('\nper-window best threshold for g31 (accuracy, thr):')
accs = []; thr = []
for nm, f, yw, _, _ in data:
    x = f['g31']; yy_ = yw.astype(int)
    ts = np.percentile(x, np.arange(2, 99, 2)); acc = [((x <= t) == yy_).mean() for t in ts]; i = int(np.argmax(acc))
    accs.append(acc[i]); thr.append(ts[i])
print('  mean acc', round(np.mean(accs), 4), 'min', round(min(accs), 4), '| thr range', round(min(thr), 1), 'to', round(max(thr), 1))
# run-length of whitened regions: horizontal vs vertical
hr, vr = [], []
for nm, f, yw, white, C in data:
    for arr, out in ((white, hr), (white.T, vr)):
        for row in arr:
            lbl, n = ndi.label(row)
            if n: out.extend(ndi.sum(row, lbl, range(1, n + 1)))
print('\nwhitened-run length: horizontal mean %.1f median %.0f | vertical mean %.1f median %.0f' % (np.mean(hr), np.median(hr), np.mean(vr), np.median(vr)))
