"""Al's two checks on top of the snap test (same method, same shifts as snap_test.py).
1) Second-ridge gate: after snapping, if another prominent ridge sits within GAP voxels of the chosen one with
   comparable prominence (smaller/larger >= RATIO), flag instead of snapping. Reports the wrong-sheet rate on
   points still snapped, and the share flagged.
2) Tight-wrap stress test: the same numbers restricted to points whose local ridge spacing (gap from the true
   ridge to its nearest prominent neighbor ridge) is in the bottom 15% of all points.
Usage: python gate_test.py <dir with images/ and labels/> [first_sample last_sample]"""
import sys, glob, numpy as np
from scipy.spatial import cKDTree
src = open(__file__.rsplit("/", 1)[0] + "/snap_test.py").read().split("results = {}")[0]
exec(src)                                   # hess, prep, snap, rng, R, dt, t, c0 from the original test
lo, hi = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (1, 10**9)
GAPS, RATIOS = [5.0], [0.5, 0.7]
rows = []                                    # one row per point per shift
for lab_f in sorted(glob.glob(sys.argv[1] + "/labels/*.tif")):
    k_id = int(lab_f[-9:-4])
    if not lo <= k_id <= hi: continue
    P = prep(lab_f.replace("labels", "images"), lab_f)
    if P is None: continue
    pts, nrm, cL, ridges, strengths = P
    thr = np.percentile(np.concatenate(strengths), 40)
    true_r = np.array([snap(cL[k], ridges[k], strengths[k], thr) for k in range(len(cL))])
    # local spacing: gap from the true ridge to the nearest other prominent ridge
    spac = np.full(len(cL), np.nan)
    for k in range(len(cL)):
        r = ridges[k][strengths[k] >= thr]
        o = r[np.abs(r - true_r[k]) > 1e-6]
        if len(o) and np.isfinite(true_r[k]): spac[k] = np.min(np.abs(o - true_r[k]))
    tree = cKDTree(pts + cL[:, None] * nrm); nb = tree.query_ball_point(pts + cL[:, None] * nrm, 6.0)
    for s in [1, 2, 3, 4]:
        sign = rng.choice([-1, 1]); sh = cL + sign * s
        raw = np.array([snap(sh[k], ridges[k], strengths[k], thr) for k in range(len(cL))])
        dsm = np.array([np.nanmedian((raw - sh)[ix]) for ix in nb])
        tgt = sh + dsm
        for k in range(len(cL)):
            if not np.isfinite(true_r[k]): continue
            m = strengths[k] >= thr
            r, p = ridges[k][m], strengths[k][m]
            if len(r) == 0 or not np.isfinite(tgt[k]): continue
            o = np.argsort(np.abs(r - tgt[k])); fin = r[o[0]]
            if len(o) > 1:
                gap = abs(r[o[1]] - r[o[0]]); pr = min(p[o[0]], p[o[1]]) / max(p[o[0]], p[o[1]])
                margin = abs(r[o[1]] - tgt[k]) - abs(r[o[0]] - tgt[k])
            else:
                gap, pr, margin = np.inf, 0.0, np.inf
            rows.append((k_id, s, abs(fin - true_r[k]) > 1.5, abs(fin - true_r[k]) <= 1, gap, pr, spac[k], margin, abs(fin - sh[k])))
    print(lab_f.split("/")[-1], len(cL), "points", flush=True)
A = np.array(rows, float)
S, WR, W1, GAP, PR, SP, MG, MV = A[:, 1], A[:, 2], A[:, 3], A[:, 4], A[:, 5], A[:, 6], A[:, 7], A[:, 8]
cut = np.nanpercentile(SP[S == 1], 15)
print(f"\npoints per shift: {int((S == 1).sum())}; tight-wrap cut (bottom 15% spacing): {cut:.2f} voxels")
def line(name, m):
    out = [f"{name:28s}"]
    for s in [1, 2, 3, 4]:
        mm = m & (S == s)
        out.append(f"{s}vox: wrong {WR[mm].mean():5.1%} ok {W1[mm].mean():4.0%}")
    return " | ".join(out)
allm = np.ones(len(A), bool); tight = SP <= cut
print(line("no gate, all points", allm))
print(line("no gate, tight wraps", tight))
for g in GAPS:
    for rt in RATIOS:
        keep = ~((GAP <= g) & (PR >= rt))
        print(line(f"gate {g:.0f}vox ratio>={rt}, all", keep))
        print(line(f"   same gate, tight wraps", keep & tight))
        fl = [f"{s}vox flagged {(~keep)[S == s].mean():.1%} (tight {(~keep)[(S == s) & tight].mean():.1%})" for s in [1, 2]]
        print("   " + "; ".join(fl))
# Alternative gate from first principles: how much closer is the chosen ridge than the runner-up?
for mg in [1.0, 2.0, 3.0]:
    keep = MG >= mg
    print(line(f"margin gate >= {mg:.0f}vox, all", keep))
    print(line(f"   same gate, tight wraps", keep & tight))
    print("   " + "; ".join(f"{s}vox flagged {(~keep)[S == s].mean():.1%} (tight {(~keep)[(S == s) & tight].mean():.1%})" for s in [1, 2]))
# Spacing-aware cap: only move a label by at most a fraction of the gap between the two nearest ridges.
for f in [0.25, 0.3, 0.4]:
    keep = MV <= f * GAP
    print(line(f"cap {f:.2f} x ridge gap, all", keep))
    print(line(f"   same cap, tight wraps", keep & tight))
    print("   " + "; ".join(f"{s}vox flagged {(~keep)[S == s].mean():.1%} (tight {(~keep)[(S == s) & tight].mean():.1%})" for s in [1, 2]))
    keep2 = keep & ~((GAP <= 5) & (PR >= 0.5))
    print(line(f"   cap {f:.2f} + Al's gate, all", keep2))
    print(line(f"   cap + gate, tight wraps", keep2 & tight))
    print("   " + "; ".join(f"{s}vox flagged {(~keep2)[S == s].mean():.1%} (tight {(~keep2)[(S == s) & tight].mean():.1%})" for s in [1, 2]))
np.save("gate_rows.npy", A)
