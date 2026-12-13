"""Held-out check of snap_labels on samples it was never tuned on (parameters frozen).

Real labels: how much of each label sits on dark space between sheets (below the sample's Otsu threshold),
the mean CT brightness under the label, and label volume, before and after snapping.
Synthetic: push the original labels s voxels off along their normals (one direction per sample), snap,
and compare with snapping the unshifted labels (Dice overlap). A tool that works lands both on the same place.
"""
import sys, json, numpy as np, tifffile
from multiprocessing import Pool
from scipy import ndimage as ndi
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from snap_labels import snap_labels, hessian_normals

import os
KAG = os.environ.get("KAGGLE_DIR", "data/kaggle")   # folder with images/ and labels/ from surfaces/kaggle
def otsu(x):
    h, e = np.histogram(x, 256); c = (e[:-1] + e[1:]) / 2; w = np.cumsum(h); m = np.cumsum(h * c)
    mt = m[-1]; wb = w; wf = w[-1] - w; mb = m / np.maximum(wb, 1); mf = (mt - m) / np.maximum(wf, 1)
    return c[np.argmax(wb * wf * (mb - mf) ** 2)]
def dice(a, b): return 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)
def shift_labels(L, s, rng):
    lab = L == 1; pts = np.argwhere(lab)
    n, _ = hessian_normals(ndi.gaussian_filter(lab.astype(np.float32), 1.0), pts)
    M = (n[:, :, None] * n[:, None, :]).mean(0); g = np.linalg.eigh(M)[1][:, -1]
    n = n * np.sign(n @ g)[:, None] * rng.choice([-1, 1])
    W = np.zeros(L.shape, np.float32); W[tuple(pts.T)] = 1; Ws = ndi.gaussian_filter(W, 1.5)
    band = ndi.binary_dilation(lab, iterations=int(s) + 2); q = np.argwhere(band); U = np.zeros((len(q), 3), np.float32)
    for c in range(3):
        F = np.zeros(L.shape, np.float32); F[tuple(pts.T)] = s * n[:, c]
        f = ndi.gaussian_filter(F, 1.5) / np.maximum(Ws, 1e-3); nrm = 1
        U[:, c] = f[tuple(q.T)]
    mag = np.linalg.norm(U, axis=1, keepdims=True); U = U / np.maximum(mag, 1e-6) * s   # exact length s
    v = ndi.map_coordinates(lab.astype(np.float32), (q - U).T, order=1, mode="constant")
    out = L.copy(); out[lab] = 0; m = np.zeros(L.shape, bool); m[tuple(q[v >= .5].T)] = True
    out[m & (L != 2)] = 1
    return out
def one(i, shifts):
    rng = np.random.default_rng(i)
    I = tifffile.imread(f"{KAG}/images/sample_{i:05d}.tif"); L = tifffile.imread(f"{KAG}/labels/sample_{i:05d}.tif")
    thr = otsu(I.ravel()[::7]); scale = np.percentile(I, 99)
    S, F, rep = snap_labels(I, L, verbose=False)
    def stats(X):
        m = X == 1; v = I[m].astype(np.float32)
        return {"dark_frac": float((v < thr).mean()), "mean_bright": float(v.mean() / scale), "vox": int(m.sum())}
    r = {"sample": i, "before": stats(L), "after": stats(S), "report": rep, "shift": {}}
    for s in shifts:
        Ls = shift_labels(L, s, rng); Ss, _, _ = snap_labels(I, Ls, verbose=False)
        r["shift"][s] = {"dice_shifted_vs_orig": dice(Ls == 1, L == 1), "dice_snapped_vs_snapped_orig": dice(Ss == 1, S == 1),
                         "dice_snapped_vs_orig": dice(Ss == 1, L == 1), "dark_shifted": stats(Ls)["dark_frac"], "dark_snapped": stats(Ss)["dark_frac"]}
    print(json.dumps(r), flush=True)
    return r
if __name__ == "__main__":
    a, b, nshift, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    jobs = [(i, [1, 2, 3] if i < a + nshift else []) for i in range(a, b + 1)]
    with Pool(3) as p: res = p.starmap(one, jobs)
    json.dump(res, open(out, "w"), indent=1)
