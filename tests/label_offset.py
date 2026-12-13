"""Test 1: do surface labels sit on the CT sheet? For sampled label voxels, look along the local sheet
normal (Hessian) and compare the label layer's center with the CT intensity ridge (sheet center)."""
import sys, glob, numpy as np, tifffile
from scipy import ndimage as ndi
rng = np.random.default_rng(0)
def hessian(v, s):
    o = {(0,0):(2,0,0),(1,1):(0,2,0),(2,2):(0,0,2),(0,1):(1,1,0),(0,2):(1,0,1),(1,2):(0,1,1)}
    return {k: ndi.gaussian_filter(v, s, order=d) for k, d in o.items()}
def analyze(img_f, lab_f, n=4000, R=8, sig=2.0):
    I = tifffile.imread(img_f).astype(np.float32); L = tifffile.imread(lab_f)
    Is = ndi.gaussian_filter(I, 1.0)
    H = hessian(I, sig)
    lab1 = (L == 1)
    known = (L != 2)
    pts = np.argwhere(lab1 & (ndi.binary_erosion(known, iterations=R+1)))
    pts = pts[(pts > R+2).all(1) & (pts < np.array(I.shape)-R-3).all(1)]
    if len(pts) == 0: return None
    pts = pts[rng.choice(len(pts), min(n, len(pts)), replace=False)]
    z, y, x = pts.T
    M = np.stack([np.stack([H[0,0][z,y,x], H[0,1][z,y,x], H[0,2][z,y,x]], -1),
                  np.stack([H[0,1][z,y,x], H[1,1][z,y,x], H[1,2][z,y,x]], -1),
                  np.stack([H[0,2][z,y,x], H[1,2][z,y,x], H[2,2][z,y,x]], -1)], -2)
    w, V = np.linalg.eigh(M)
    i = np.argmax(np.abs(w), 1)
    nrm = V[np.arange(len(pts)), :, i]          # sheet normal
    lam = w[np.arange(len(pts)), i]
    plate = (lam < 0) & (np.abs(w).min(1) * 0 + np.sort(np.abs(w), 1)[:, 1] < 0.5 * np.abs(lam))
    t = np.arange(-R, R + 0.01, 0.25)
    coords = pts[:, None, :] + t[None, :, None] * nrm[:, None, :]
    cc = coords.reshape(-1, 3).T
    prof_I = ndi.map_coordinates(Is, cc, order=1).reshape(len(pts), -1)
    prof_L = ndi.map_coordinates(lab1.astype(np.float32), cc, order=1).reshape(len(pts), -1)
    prof_K = ndi.map_coordinates(known.astype(np.float32), cc, order=0).reshape(len(pts), -1)
    out = []
    for k in range(len(pts)):
        if not plate[k] or prof_K[k].min() < 1: continue
        pl = prof_L[k]; c0 = len(t)//2
        # contiguous label run through the center
        on = pl > 0.5; a = c0; b = c0
        while a > 0 and on[a-1]: a -= 1
        while b < len(t)-1 and on[b+1]: b += 1
        cL = 0.5 * (t[a] + t[b]); thick = t[b] - t[a] + 0.25
        pi = prof_I[k]
        # nearest local max of intensity to label center
        mx = np.where((pi[1:-1] > pi[:-2]) & (pi[1:-1] >= pi[2:]))[0] + 1
        if len(mx) == 0: continue
        j = mx[np.argmin(np.abs(t[mx] - cL))]
        contrast = pi[j] - np.median(pi)
        out.append((t[j] - cL, thick, contrast, t[a], t[b]))
    return np.array(out)
if __name__ == "__main__":
    allr = []
    for lab_f in sorted(glob.glob(sys.argv[1] + "/labels/*.tif")):
        r = analyze(lab_f.replace("labels", "images"), lab_f)
        if r is None or len(r) == 0: print(lab_f.split('/')[-1], "no usable points"); continue
        off = r[:, 0]
        print(f"{lab_f.split('/')[-1]} n={len(r)} thick med {np.median(r[:,1]):.2f}  offset med {np.median(off):+.2f}  |off| med {np.median(np.abs(off)):.2f}  p90 {np.percentile(np.abs(off),90):.2f}  frac>1.5 {(np.abs(off)>1.5).mean():.2f}", flush=True)
        allr.append(r)
    A = np.vstack(allr); off = A[:, 0]
    print(f"ALL n={len(A)} thick med {np.median(A[:,1]):.2f} |offset| med {np.median(np.abs(off)):.2f} p75 {np.percentile(np.abs(off),75):.2f} p90 {np.percentile(np.abs(off),90):.2f} frac>1 {(np.abs(off)>1).mean():.2f} frac>2 {(np.abs(off)>2).mean():.2f}")
    np.save("offsets.npy", A)
