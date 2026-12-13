"""Is the label-to-ridge offset real (spatially coherent) or measurement noise? Compare offsets at
pairs of points 3 voxels apart along the sheet. Also a synthetic noise-floor check."""
import sys, glob, numpy as np, tifffile
from scipy import ndimage as ndi
sys.path.insert(0, __file__.rsplit("/", 1)[0] if "/" in __file__ else ".")
rng = np.random.default_rng(1)
def hess(v, s):
    o = {(0,0):(2,0,0),(1,1):(0,2,0),(2,2):(0,0,2),(0,1):(1,1,0),(0,2):(1,0,1),(1,2):(0,1,1)}
    return {k: ndi.gaussian_filter(v, s, order=d) for k, d in o.items()}
def frame(H, p):
    z, y, x = p.T
    M = np.stack([np.stack([H[0,0][z,y,x], H[0,1][z,y,x], H[0,2][z,y,x]], -1),
                  np.stack([H[0,1][z,y,x], H[1,1][z,y,x], H[1,2][z,y,x]], -1),
                  np.stack([H[0,2][z,y,x], H[1,2][z,y,x], H[2,2][z,y,x]], -1)], -2)
    w, V = np.linalg.eigh(M); o = np.argsort(-np.abs(w), 1)
    n = V[np.arange(len(p)), :, o[:, 0]]; tg = V[np.arange(len(p)), :, o[:, 2]]
    lam = w[np.arange(len(p)), o[:, 0]]; l2 = np.abs(w[np.arange(len(p)), o[:, 1]])
    return n, tg, (lam < 0) & (l2 < 0.5 * np.abs(lam))
def offsets(Is, lab1, known, P, N, R=8):
    t = np.arange(-R, R + .01, .25); c0 = len(t)//2
    cc = (P[:, None, :] + t[None, :, None] * N[:, None, :]).reshape(-1, 3).T
    pI = ndi.map_coordinates(Is, cc, order=1).reshape(len(P), -1)
    pL = ndi.map_coordinates(lab1, cc, order=1).reshape(len(P), -1)
    pK = ndi.map_coordinates(known, cc, order=0).reshape(len(P), -1)
    out = np.full(len(P), np.nan)
    for k in range(len(P)):
        if pK[k].min() < 1: continue
        on = pL[k] > .5
        if not on[c0]:
            idx = np.where(on)[0]
            if len(idx) == 0: continue
            c = idx[np.argmin(np.abs(idx - c0))]
        else: c = c0
        a = b = c
        while a > 0 and on[a-1]: a -= 1
        while b < len(t)-1 and on[b+1]: b += 1
        cL = .5 * (t[a] + t[b]); pi = pI[k]
        mx = np.where((pi[1:-1] > pi[:-2]) & (pi[1:-1] >= pi[2:]))[0] + 1
        if len(mx): out[k] = t[mx[np.argmin(np.abs(t[mx] - cL))]] - cL
    return out
res = []
for lab_f in sorted(glob.glob(sys.argv[1] + "/labels/*.tif")):
    I = tifffile.imread(lab_f.replace("labels", "images")).astype(np.float32); L = tifffile.imread(lab_f)
    Is = ndi.gaussian_filter(I, 1.0); H = hess(I, 2.0)
    lab1 = (L == 1).astype(np.float32); known = (L != 2).astype(np.float32)
    pts = np.argwhere((L == 1) & ndi.binary_erosion(L != 2, iterations=12))
    pts = pts[(pts > 12).all(1) & (pts < 307).all(1)]
    if len(pts) < 100: continue
    pts = pts[rng.choice(len(pts), min(3000, len(pts)), replace=False)]
    n, tg, ok = frame(H, pts); pts, n, tg = pts[ok], n[ok], tg[ok]
    q = np.rint(pts + 3 * tg).astype(int)
    a = offsets(Is, lab1, known, pts.astype(float), n)
    b = offsets(Is, lab1, known, q.astype(float), n)   # same normal, neighbor point
    m = ~np.isnan(a) & ~np.isnan(b)
    r = np.corrcoef(a[m], b[m])[0, 1]
    res.append((a[m], b[m]))
    print(f"{lab_f.split('/')[-1]} pairs {m.sum()} corr(offset, neighbor offset) {r:.2f}  |a-b| med {np.median(np.abs(a[m]-b[m])):.2f}", flush=True)
A = np.concatenate([x[0] for x in res]); B = np.concatenate([x[1] for x in res])
print(f"ALL pairs {len(A)} corr {np.corrcoef(A, B)[0,1]:.2f}  |offset| med {np.median(np.abs(A)):.2f}  |a-b| med {np.median(np.abs(A-B)):.2f}")
