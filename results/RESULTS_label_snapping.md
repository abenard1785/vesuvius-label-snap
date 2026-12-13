# Surface label snapping: kill test (Dec 12, 2026)

Data: first 16 samples of the public surface-detection set (HF bucket scrollprize/datasets, surfaces/kaggle), 320^3 CT crops with labels (1 = sheet surface, 0 = background, 2 = unlabeled). About 28,000 label points sampled.

Method: sheet normal from the Hessian (sigma 2). Along each normal, compare the center of the label layer with the nearest CT intensity ridge (sheet center), smoothed CT (sigma 1), ridges kept above the 40th percentile of prominence.

## Test 1: do real labels already sit on the sheet?
- Label layer is about 3 voxels thick.
- Label center to ridge: median 1.0 voxel, 75th percentile 1.9, 90th 2.5; 48% over 1 voxel, 18% over 2. No overall bias (median signed offset about 0).
- The offset is spatially coherent: points 3 voxels apart along the sheet have offset correlation 0.67, so it is mostly real local misplacement, not measurement noise.
- Verdict: pass. There is something to fix.

## Test 2: does snapping pull shifted labels back?
Shift every label point in a sample by the same 1 to 4 voxels along the normal (random sign), snap to the nearest prominent ridge, smooth the correction over a 6 voxel neighborhood, snap again. Ridge spacing along the normal: median 8.25 voxels, 10th percentile 5.

| Shift | Before: distance to correct ridge | After: on correct ridge within 1 voxel | Landed on wrong sheet |
|---|---|---|---|
| 1 voxel | 1.4 | 98% | 1.6% |
| 2 voxels | 2.1 | 96% | 3.6% |
| 3 voxels | 3.1 | 93% | 7.5% |
| 4 voxels | 4.0 | 85% | 15.2% |

Measured against the original (unshifted) label rather than the ridge, about 50% end within 1 voxel, the same as the original labels themselves, because snapping moves points to the CT ridge, which is where the original labels miss by about 1 voxel.

Verdict: pass for shifts up to 2 voxels (under the 5% wrong-sheet limit), fail at 3 and 4 voxels. Real label errors are 82% at 2 voxels or less, so a tool that only corrects up to 2 voxels and flags the rest covers most real cases.

## Caveats
- "Correct ridge" is defined by the same ridge finder, so the after-snap distance is partly self-consistent; the wrong-sheet rate and the Test 1 coherence are the independent parts.
- Not shown: that snapped labels train a better surface model (needs a GPU), or that the ridge is exactly where the annotators meant the surface to be.
- Only one dataset (16 samples). No existing voxel-label snapping tool found in the villa repo (checked Dec 12).

Scripts: label_offset.py (Test 1), offset_coherence.py (coherence), snap_test.py (Test 2).
