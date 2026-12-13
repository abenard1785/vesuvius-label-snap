"""Test 2: shift label centers 1-4 voxels along the sheet normal (same shift across a sample, random sign),
snap back to the CT intensity ridge, and score against the ridge the original label sat on."""
import sys, glob, numpy as np, tifffile
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
rng = np.random.default_rng(2)
R, dt = 12, 0.25
t = np.arange(-R, R + 1e-6, dt); c0 = len(t) // 2
def hess(v, s):
    o = {(0,0):(2,0,0),(1,1):(0,2,0),(2,2):(0,0,2),(0,1):(1,1,0),(0,2):(1,0,1),(1,2):(0,1,1)}
    return {k: ndi.gaussian_filter(v, s, order=d) for k, d in o.items()}
def prep(img_f, lab_f, n=3000):
    I = tifffile.imread(img_f).astype(np.float32); L = tifffile.imread(lab_f)
    Is = ndi.gaussian_filter(I, 1.0); H = hess(I, 2.0)
    pts = np.argwhere((L == 1) & ndi.binary_erosion(L != 2, iterations=6))
    pts = pts[(pts > R + 2).all(1) & (pts < np.array(I.shape) - R - 3).all(1)]
    if len(pts) < 200: return None
    pts = pts[rng.choice(len(pts), min(n, len(pts)), replace=False)]
    z, y, x = pts.T
    M = np.stack([np.stack([H[0,0][z,y,x], H[0,1][z,y,x], H[0,2][z,y,x]], -1),
                  np.stack([H[0,1][z,y,x], H[1,1][z,y,x], H[1,2][z,y,x]], -1),
                  np.stack([H[0,2][z,y,x], H[1,2][z,y,x], H[2,2][z,y,x]], -1)], -2)
    w, V = np.linalg.eigh(M); o = np.argsort(-np.abs(w), 1); ar = np.arange(len(pts))
    nrm = V[ar, :, o[:, 0]]; lam = w[ar, o[:, 0]]; l2 = np.abs(w[ar, o[:, 1]])
    ok = (lam < 0) & (l2 < 0.5 * np.abs(lam)); pts, nrm = pts[ok], nrm[ok]
    cc = (pts[:, None, :] + t[None, :, None] * nrm[:, None, :]).reshape(-1, 3).T
    pI = ndi.map_coordinates(Is, cc, order=1).reshape(len(pts), -1)
    pL = ndi.map_coordinates((L == 1).astype(np.float32), cc, order=1).reshape(len(pts), -1)
    keep, cLs, ridges, strengths = [], [], [], []
    for k in range(len(pts)):
        on = pL[k] > .5
        if not on[c0]: continue
        a = b = c0
        while a > 0 and on[a-1]: a -= 1
        while b < len(t)-1 and on[b+1]: b += 1
        pi = pI[k]
        mx = np.where((pi[1:-1] > pi[:-2]) & (pi[1:-1] >= pi[2:]))[0] + 1
        if len(mx) == 0: continue
        prom = pi[mx] - ndi.minimum_filter1d(pi, int(4/dt))[mx]   # local prominence
        keep.append(k); cLs.append(.5 * (t[a] + t[b])); ridges.append(t[mx]); strengths.append(prom)
    return pts[keep], nrm[keep], np.array(cLs), ridges, strengths
def snap(pos, rid, stren, min_prom):
    m = stren >= min_prom
    if not m.any(): return np.nan
    r = rid[m]; return r[np.argmin(np.abs(r - pos))]
results = {}
spacings = []
for lab_f in sorted(glob.glob(sys.argv[1] + "/labels/*.tif")):
    P = prep(lab_f.replace("labels", "images"), lab_f)
    if P is None: continue
    pts, nrm, cL, ridges, strengths = P
    allprom = np.concatenate(strengths); thr = np.percentile(allprom, 40)
    true_r = np.array([snap(cL[k], ridges[k], strengths[k], thr) for k in range(len(cL))])
    for k in range(len(cL)):
        r = np.sort(ridges[k][strengths[k] >= thr]); 
        if len(r) > 1: spacings += list(np.diff(r))
    tree = cKDTree(pts + cL[:, None] * nrm)
    nb = tree.query_ball_point(pts + cL[:, None] * nrm, 6.0)
    for s in [1, 2, 3, 4]:
        sign = rng.choice([-1, 1]); sh = cL + sign * s
        raw = np.array([snap(sh[k], ridges[k], strengths[k], thr) for k in range(len(cL))])
        d = raw - sh
        dsm = np.array([np.nanmedian(d[ix]) for ix in nb])           # smooth the correction along the sheet
        fin = np.array([snap(sh[k] + dsm[k], ridges[k], strengths[k], thr) for k in range(len(cL))])
        good = ~np.isnan(true_r) & ~np.isnan(fin)
        res = results.setdefault(s, {"before": [], "after_ridge": [], "after_label": [], "wrong": [], "orig_off": []})
        res["before"] += list(np.abs(sh - true_r)[good]); res["after_ridge"] += list(np.abs(fin - true_r)[good])
        res["after_label"] += list(np.abs(fin - cL)[good]); res["wrong"] += list((np.abs(fin - true_r) > 1.5)[good])
        res["orig_off"] += list(np.abs(cL - true_r)[good])
    print(lab_f.split('/')[-1], "points", len(cL), flush=True)
print(f"ridge spacing along normal: median {np.median(spacings):.2f}, p10 {np.percentile(spacings,10):.2f} voxels")
print("shift | before: dist to correct ridge | after: dist to correct ridge | after: dist to original label | wrong sheet")
for s, r in results.items():
    b, a, al, w = map(np.array, (r["before"], r["after_ridge"], r["after_label"], r["wrong"]))
    print(f"  {s} vox | med {np.median(b):.2f} | med {np.median(a):.2f} (within 1: {(a<=1).mean():.0%}) | med {np.median(al):.2f} (within 1: {(al<=1).mean():.0%}) | {w.mean():.1%}")
print(f"unshifted original labels: med dist to ridge {np.median(results[1]['orig_off']):.2f}, within 1 voxel {(np.array(results[1]['orig_off'])<=1).mean():.0%}")
