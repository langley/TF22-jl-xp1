import sys, glob, os
import numpy as np, cv2
from scipy import ndimage as ndi
from scipy.signal import find_peaks
d = sys.argv[1]
def rot(img, ang, c):
    M = cv2.getRotationMatrix2D(c, ang, 1.0)
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderValue=0)
wins = []
for e in sorted(glob.glob(os.path.join(d, '*_edit.jpg'))):
    o = e.replace('_edit', '')
    A = cv2.imread(o)[:, :, ::-1]; B = cv2.imread(e)[:, :, ::-1]
    diff = np.abs(A.astype(int) - B.astype(int)).max(axis=2)
    M = ndi.binary_dilation(diff > 30, iterations=12)
    lab, n = ndi.label(M); sizes = ndi.sum(M, lab, range(1, n + 1))
    for i in np.argsort(sizes)[::-1][:2]:
        ys, xs = np.where(lab == i + 1)
        (cx, cy), r = cv2.minEnclosingCircle(np.stack([xs, ys], 1).astype(np.float32)); r -= 12
        x0, x1, y0, y1 = int(cx - r) - 6, int(cx + r) + 7, int(cy - r) - 6, int(cy + r) + 7
        a = A[y0:y1, x0:x1].astype(np.float32)
        g = a[:, :, 1] - np.maximum(a[:, :, 0], a[:, :, 2])
        yy, xx = np.mgrid[y0:y1, x0:x1]
        C = (((xx - cx) ** 2 + (yy - cy) ** 2) <= r ** 2).astype(np.float32)
        W = ((diff[y0:y1, x0:x1] > 30) & (C > 0)).astype(np.float32)
        c = ((x1 - x0) / 2, (y1 - y0) / 2)
        best = None
        for ang in np.arange(-8, 8.01, 0.5):
            Cr = rot(C, ang, c); gr = rot(g * C, ang, c)
            ok = Cr.sum(1) >= 20
            p = gr.sum(1)[ok] / Cr.sum(1)[ok]
            v = p.var()
            if best is None or v > best[0]: best = (v, ang)
        ang = best[1]
        Cr = rot(C, ang, c); gr = rot(g * C, ang, c); Wr = rot(W, ang, c)
        ok = Cr.sum(1) >= 20
        pg = np.where(ok, gr.sum(1) / np.maximum(Cr.sum(1), 1), np.nan)
        fw = np.where(ok, Wr.sum(1) / np.maximum(Cr.sum(1), 1), np.nan)
        wins.append((os.path.basename(e)[:-14], ang, pg, fw, ok))
print('tilt angle (deg): mean %.2f  min %.1f  max %.1f' % (np.mean([w[1] for w in wins]), min(w[1] for w in wins), max(w[1] for w in wins)))
# how clean are whitened rows?
allf = np.concatenate([w[3][w[4]] for w in wins])
print('row whitened-fraction: <0.05: %.2f | 0.05-0.5: %.2f | 0.5-0.95: %.2f | >0.95: %.2f' % ((allf < .05).mean(), ((allf >= .05) & (allf < .5)).mean(), ((allf >= .5) & (allf < .95)).mean(), (allf >= .95).mean()))
# true bands: runs of rows with fw>0.5
th, cnt = [], []
for nm, ang, pg, fw, ok in wins:
    t = np.nan_to_num(fw) > 0.5
    lbl, n = ndi.label(t); cnt.append(n)
    th.extend(ndi.sum(t, lbl, range(1, n + 1)))
print('true gap bands per window: mean %.1f | thickness rows mean %.1f median %.0f p10/p90 %s' % (np.mean(cnt), np.mean(th), np.median(th), np.percentile(th, [10, 90])))
# row-level classification from row-mean greenness
P = np.concatenate([w[2][w[4]] for w in wins]); Y = (np.concatenate([w[3][w[4]] for w in wins]) > 0.5)
ts = np.percentile(P, np.arange(2, 99, 2)); acc = [((P <= t) == Y).mean() for t in ts]; i = int(np.argmax(acc)); T = ts[i]
print('row-level: best global thr on row-mean greenness = %.1f, strict acc = %.4f' % (T, acc[i]))
tol_ok = []; tp = fp = fn = 0
for nm, ang, pg, fw, ok in wins:
    pr = ok & (pg <= T); tr = ok & (fw > 0.5)
    trd = ndi.binary_dilation(tr, iterations=1); prd = ndi.binary_dilation(pr, iterations=1)
    tp += (pr & trd).sum(); fp += (pr & ~trd).sum(); fn += (tr & ~prd).sum()
    # tolerant acc: pred matches truth in +-1 row neighbourhood
    cor = ((pr & trd) | (~pr & ~(trd & ~tr) | (~pr & ~tr)))  # simple lenient score
    tol_ok.append(((pr == tr) | (pr & trd) | (~pr & ~tr)).sum() / ok.sum() if False else ((pr == tr) | (pr & trd) | (tr & prd))[ok].mean())
print('row-level with +-1 row tolerance: acc = %.4f | precision %.3f recall %.3f' % (np.mean(tol_ok), tp / max(tp + fp, 1), tp / max(tp + fn, 1) if False else 1 - fn / max((tr_total := sum((np.nan_to_num(w[3]) > .5).sum() for w in wins)), 1)))
# peak-based band match
tpk = fpk = fnk = 0
for nm, ang, pg, fw, ok in wins:
    p = np.nan_to_num(pg, nan=np.nanmax(pg))
    pk, pr_ = find_peaks(-p, prominence=6)
    t = np.nan_to_num(fw) > 0.5; lbl, n = ndi.label(t)
    cen = [np.mean(np.where(lbl == k + 1)[0]) for k in range(n)]
    used = set()
    for q in pk:
        m = [j for j, c_ in enumerate(cen) if abs(c_ - q) <= 2 and j not in used]
        if m: used.add(m[0]); tpk += 1
        else: fpk += 1
    fnk += n - len(used)
print('peak-based gap detection (|dy|<=2 px): precision %.3f recall %.3f (tp %d fp %d fn %d)' % (tpk / max(tpk + fpk, 1), tpk / max(tpk + fnk, 1), tpk, fpk, fnk))
