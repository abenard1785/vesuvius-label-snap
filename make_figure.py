"""Before/after picture: CT slice with the original label (red) and the snapped label (green)."""
import sys, numpy as np, tifffile, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
img, lab, snapped, flags, out = sys.argv[1:6]
z = int(sys.argv[6]) if len(sys.argv) > 6 else None
box = [int(v) for v in sys.argv[7].split(",")] if len(sys.argv) > 7 else None   # y0,y1,x0,x1 zoom
I = tifffile.imread(img); L = tifffile.imread(lab); S = tifffile.imread(snapped); F = tifffile.imread(flags)
if z is None: z = int(np.argmax(((S == 1) != (L == 1)).sum((1, 2))))
if box:
    ys, xs = slice(box[0], box[1]), slice(box[2], box[3])
    I, L, S, F = (a[:, ys, xs] for a in (I, L, S, F))
def edge(m): return m & ~ndi.binary_erosion(m)
fig, ax = plt.subplots(1, 3, figsize=(16, 5.6))
lo, hi = np.percentile(I[z], [1, 99])
for a in ax: a.imshow(I[z], cmap="gray", vmin=lo, vmax=hi, interpolation="nearest"); a.set_axis_off()
def over(a, m, col):
    rgba = np.zeros(m.shape + (4,)); rgba[m] = col; a.imshow(rgba, interpolation="nearest")
over(ax[0], L[z] == 1, (1, .2, .2, .55)); ax[0].set_title("Original label (red)")
over(ax[1], S[z] == 1, (.2, 1, .2, .55)); ax[1].set_title("Snapped label (green)")
over(ax[2], F[z] == 1, (1, .6, 0, .8)); over(ax[2], F[z] == 2, (.3, .5, 1, .6))
over(ax[2], F[z] == 3, (1, .2, 1, .8)); ax[2].set_title("Review: orange move too big, blue unclear, pink too close")
fig.suptitle(f"{img.split('/')[-1]}, slice z = {z}"); fig.tight_layout(); fig.savefig(out, dpi=90)
print("saved", out, "z", z)
