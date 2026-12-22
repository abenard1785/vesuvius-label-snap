"""snap_labels: move surface labels onto the papyrus sheet they were drawn on.

For each labeled voxel the tool finds the local sheet normal (Hessian of the CT, sigma 2), reads the CT
intensity and the label along that normal, and measures how far the label layer's center sits from the
nearest prominent intensity ridge (the sheet center). The correction is smoothed along the sheet so whole
patches move together, then re-snapped. Shifts up to --max-shift voxels (default 2) are applied, but never more than 0.3 of the gap to the next
sheet, and not at all where a second sheet of similar strength is within 5 voxels. Everything else (larger
shifts, no clear sheet, sheets too close to tell apart) stays where it is and goes into a flag mask for a person.

Label convention (Vesuvius surface data): 1 = surface, 0 = background, 2 = unlabeled. Unlabeled voxels are
never changed.

Usage:
  python snap_labels.py image.tif label.tif out_label.tif [--flags flags.tif] [--report report.json]
  Inputs and outputs may be TIFF files or Zarr / OME-Zarr stores (paths ending in .zarr).
"""
import argparse, json, time
import numpy as np, tifffile
from scipy import ndimage as ndi

R, DT = 8.0, 0.5                      # profile half-length and step along the normal (voxels)
T = np.arange(-R, R + 1e-6, DT); C0 = len(T) // 2


def hessian_normals(I, pts, sigma=2.0):
    """Unit sheet normal, and a sheet-likeness test, at each point."""
    orders = {(0, 0): (2, 0, 0), (1, 1): (0, 2, 0), (2, 2): (0, 0, 2), (0, 1): (1, 1, 0), (0, 2): (1, 0, 1), (1, 2): (0, 1, 1)}
    z, y, x = pts.T
    h = {k: ndi.gaussian_filter(I, sigma, order=o)[z, y, x] for k, o in orders.items()}
    M = np.stack([np.stack([h[0, 0], h[0, 1], h[0, 2]], -1),
                  np.stack([h[0, 1], h[1, 1], h[1, 2]], -1),
                  np.stack([h[0, 2], h[1, 2], h[2, 2]], -1)], -2)
    w, V = np.linalg.eigh(M)
    o = np.argsort(-np.abs(w), 1); ar = np.arange(len(pts))
    n = V[ar, :, o[:, 0]]; lam = w[ar, o[:, 0]]; l2 = np.abs(w[ar, o[:, 1]])
    sheet = (lam < 0) & (l2 < 0.5 * np.abs(lam))      # bright plate: one strong negative curvature
    return n.astype(np.float32), sheet


def profiles(vol, pts, n, order=1, chunk=400000):
    out = np.empty((len(pts), len(T)), np.float32)
    for i in range(0, len(pts), chunk):
        p, nn = pts[i:i + chunk], n[i:i + chunk]
        cc = (p[:, None, :] + T[None, :, None] * nn[:, None, :]).reshape(-1, 3).T
        out[i:i + chunk] = ndi.map_coordinates(vol, cc, order=order, mode="nearest").reshape(len(p), -1)
    return out


def label_center(pL):
    """Center (along the normal) of the contiguous label run through the profile middle."""
    on = pL > 0.5
    left = on[:, :C0 + 1][:, ::-1]; right = on[:, C0:]
    nl = np.where((~left).any(1), np.argmin(left, 1), left.shape[1]) - 1      # voxels on, going left
    nr = np.where((~right).any(1), np.argmin(right, 1), right.shape[1]) - 1
    return 0.5 * (T[C0 - nl] + T[C0 + nr]), on[:, C0]


def ridge_table(pI):
    """Positions and prominence of intensity maxima along each profile (inf where none)."""
    mx = np.zeros_like(pI, bool)
    mx[:, 1:-1] = (pI[:, 1:-1] > pI[:, :-2]) & (pI[:, 1:-1] >= pI[:, 2:])
    prom = pI - ndi.minimum_filter1d(pI, int(4 / DT) + 1, axis=1)
    return mx, prom


def snap_to(target, mx, prom, thr, second=False):
    """Nearest prominent ridge to each target position; nan if none. With second=True also returns the gap
    to the runner-up ridge and the runner-up's prominence relative to the chosen one (smaller/larger)."""
    good = mx & (prom >= thr)
    dist = np.where(good, np.abs(T[None, :] - target[:, None]), np.inf)
    ar = np.arange(len(target))
    j = np.argmin(dist, 1)
    r = T[j].astype(np.float32); r[~np.isfinite(dist[ar, j])] = np.nan
    if not second: return r
    d2 = dist.copy(); d2[ar, j] = np.inf; j2 = np.argmin(d2, 1)
    has2 = np.isfinite(d2[ar, j2])
    gap = np.where(has2, np.abs(T[j2] - T[j]), np.inf).astype(np.float32)
    p1, p2 = prom[ar, j], prom[ar, j2]
    ratio = np.where(has2, np.minimum(p1, p2) / np.maximum(np.maximum(p1, p2), 1e-6), 0).astype(np.float32)
    return r, gap, ratio


def smooth_field(shape, pts, u, valid, sigma):
    """Normalized Gaussian smoothing of a vector field defined on label voxels."""
    W = np.zeros(shape, np.float32); W[tuple(pts[valid].T)] = 1
    Ws = ndi.gaussian_filter(W, sigma)
    out = np.zeros_like(u)
    for c in range(3):
        F = np.zeros(shape, np.float32); F[tuple(pts[valid].T)] = u[valid, c]
        out[:, c] = (ndi.gaussian_filter(F, sigma) / np.maximum(Ws, 1e-6))[tuple(pts.T)]
    return out, Ws[tuple(pts.T)]


def _unused_splat(shape, pts, u):
    """Move voxels by u with trilinear splatting; returns occupancy."""
    A = np.zeros(shape, np.float32)
    q = pts + u; f = np.floor(q).astype(int); w = q - f
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                g = f + [dz, dy, dx]
                ww = (w[:, 0] if dz else 1 - w[:, 0]) * (w[:, 1] if dy else 1 - w[:, 1]) * (w[:, 2] if dx else 1 - w[:, 2])
                ok = (g >= 0).all(1) & (g < np.array(shape)).all(1)
                np.add.at(A, tuple(g[ok].T), ww[ok])
    return A


def snap_labels(I, L, max_shift=2.0, prom_pct=40, smooth_sigma=3.0, min_support=0.1, gap_frac=0.3, close_gap=5.0, close_ratio=0.5, verbose=True):
    t0 = time.time()
    I = I.astype(np.float32)
    Is = ndi.gaussian_filter(I, 1.0)
    lab = (L == 1)
    pts = np.argwhere(lab)
    # Sheet direction: the CT's own normal where the CT shows a clear sheet that faces the same way as the
    # label layer (confident points); the label layer's normal elsewhere. Only confident points set the
    # correction in pass 1; smoothing then carries it to the rest of the patch.
    nL, _ = hessian_normals(ndi.gaussian_filter(lab.astype(np.float32), 1.0), pts)
    nC, sheetC = hessian_normals(I, pts)
    conf = sheetC & (np.abs((nC * nL).sum(1)) > 0.8)      # CT shows a clear sheet facing the same way
    n = np.where(conf[:, None], nC, nL)
    sheet = np.ones(len(pts), bool)
    pI = profiles(Is, pts, n)
    pL = profiles(lab.astype(np.float32), pts, n)
    cL, on = label_center(pL)
    mx, prom = ridge_table(pI)
    thr = np.percentile(prom[mx], prom_pct) if mx.any() else np.inf
    # pass 1: raw snap, as a displacement vector (the normal's sign is arbitrary, the vector is not)
    r1 = snap_to(cL, mx, prom, thr)
    ok1 = conf & on & np.isfinite(r1) & (np.abs(r1 - cL) <= 2 * max_shift + 1)
    u1 = ((np.nan_to_num(r1) - cL)[:, None] * n).astype(np.float32)
    us, support = smooth_field(L.shape, pts, u1, ok1, smooth_sigma)
    # pass 2: re-snap from the smoothed prediction, so a patch moves to one sheet together
    pred = cL + (us * n).sum(1)
    r2, gap, ratio = snap_to(pred, mx, prom, thr, second=True)
    d = r2 - cL
    found = sheet & on & np.isfinite(d) & (np.abs(d - (pred - cL)) <= 1.0)
    already = found & (np.abs(d) <= 0.5)
    # Safety gates (tested in gate_test.py): never move more than gap_frac of the distance between the two
    # nearest sheets, and don't move when a second sheet of similar strength is within close_gap voxels.
    cap = np.minimum(max_shift, gap_frac * gap)
    ambiguous = found & ~already & ((np.abs(d) > cap) & (np.abs(d) <= max_shift) | ((gap <= close_gap) & (ratio >= close_ratio)))
    move = found & ~already & ~ambiguous & (np.abs(d) <= max_shift)
    # where the CT shows no ridge of its own, follow the patch: take the neighbors' smoothed shift if enough
    # confident neighbors agree on it and it is small
    follow = ~found & ~np.isfinite(d) & (support >= min_support) & (np.abs(pred - cL) <= max_shift)
    d = np.where(follow, pred - cL, d)
    move = move | (follow & (np.abs(d) > 0.5))
    already = already | (follow & (np.abs(d) <= 0.5))
    too_far = found & ~ambiguous & (np.abs(d) > max_shift)
    unclear = ~found & ~follow
    flag = too_far | unclear | ambiguous
    # displacement field: moved voxels carry their shift, every other label voxel carries zero
    u = np.where(move[:, None], d[:, None] * n, 0).astype(np.float32)
    W = np.zeros(L.shape, np.float32); W[tuple(pts.T)] = 1
    band = ndi.binary_dilation(lab, iterations=int(np.ceil(max_shift)) + 2)
    Ws = ndi.gaussian_filter(W, 1.0)
    q = np.argwhere(band)
    U = np.zeros((len(q), 3), np.float32)
    for c in range(3):
        F = np.zeros(L.shape, np.float32); F[tuple(pts.T)] = u[:, c]
        U[:, c] = (ndi.gaussian_filter(F, 1.0) / np.maximum(Ws, 1e-3))[tuple(q.T)]
    # backward warp: each output voxel takes the label found where it came from (keeps thickness, no holes)
    src = (q - U).T
    v = ndi.map_coordinates(lab.astype(np.float32), src, order=1, mode="constant")
    newlab = np.zeros(L.shape, bool); newlab[tuple(q[v >= 0.5].T)] = True
    newlab &= (L != 2)
    out = L.copy(); out[lab] = 0; out[newlab] = 1
    F = np.zeros(L.shape, np.uint8)
    F[tuple(pts[too_far].T)] = 1; F[tuple(pts[unclear].T)] = 2; F[tuple(pts[ambiguous].T)] = 3
    rep = {"label_voxels": int(len(pts)), "clear_sheet": float(conf.mean()), "already_on_sheet": float(already.mean()), "moved": float(move.mean()), "followed_neighbors": float(follow.mean()),
           "flagged_too_far": float(too_far.mean()), "flagged_unclear": float(unclear.mean()), "flagged_close_sheets": float(ambiguous.mean()),
           "median_abs_offset_found": float(np.median(np.abs(d[found]))) if found.any() else 0.0,
           "median_abs_shift_applied": float(np.median(np.abs(d[move]))) if move.any() else 0.0,
           "label_voxels_after": int(newlab.sum()), "seconds": round(time.time() - t0, 1),
           "params": {"max_shift": max_shift, "prom_pct": prom_pct, "smooth_sigma": smooth_sigma, "gap_frac": gap_frac, "close_gap": close_gap, "close_ratio": close_ratio}}
    if verbose: print(json.dumps(rep))
    return out, F, rep


def load(path):
    """Read a 3D array from a TIFF or a Zarr / OME-Zarr store (first scale level if it is a group)."""
    if path.rstrip("/").endswith(".zarr"):
        import zarr
        z = zarr.open(path, mode="r")
        if hasattr(z, "array_keys"):                      # group: take the first (finest) level
            z = z[sorted(z.array_keys())[0]]
        return np.asarray(z[:])
    return tifffile.imread(path)


def save(path, arr):
    """Write a 3D array as TIFF, or as a Zarr array if the path ends in .zarr."""
    if path.rstrip("/").endswith(".zarr"):
        import zarr
        z = zarr.open(path, mode="w", shape=arr.shape, chunks=(64, 64, 64), dtype=arr.dtype)
        z[:] = arr
    else:
        tifffile.imwrite(path, arr, compression="zlib")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image"); ap.add_argument("label"); ap.add_argument("out")
    ap.add_argument("--flags", help="write a uint8 mask for review: 1 = needs a shift larger than --max-shift, 2 = no clear sheet, 3 = sheets too close to tell apart")
    ap.add_argument("--report", help="write a JSON summary")
    ap.add_argument("--max-shift", type=float, default=2.0)
    ap.add_argument("--prom-pct", type=float, default=40)
    ap.add_argument("--smooth-sigma", type=float, default=3.0)
    ap.add_argument("--gap-frac", type=float, default=0.3, help="never move more than this fraction of the gap to the next sheet")
    ap.add_argument("--close-gap", type=float, default=5.0)
    ap.add_argument("--close-ratio", type=float, default=0.5)
    a = ap.parse_args()
    out, F, rep = snap_labels(load(a.image), load(a.label), a.max_shift, a.prom_pct, a.smooth_sigma,
                              gap_frac=a.gap_frac, close_gap=a.close_gap, close_ratio=a.close_ratio)
    save(a.out, out)
    if a.flags: save(a.flags, F)
    if a.report: json.dump(rep, open(a.report, "w"), indent=2)


if __name__ == "__main__":
    main()
