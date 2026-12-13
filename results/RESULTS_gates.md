# Al's two checks on label snapping (Dec 13, 2026)

Same method and same synthetic shifts as RESULTS_label_snapping.md (labels pushed 1 to 4 voxels off along
the sheet normal, then snapped). "Wrong sheet" = the snap landed on a different sheet from the one the label
started on. Script: tests/gate_test.py. Tuned on samples 1-16, then checked unchanged on samples 17-36 (held out).
Numbers below are the held-out ones (17-36, 27,078 points per shift); the tuning set agreed within about 1 point.

## 1. Second-ridge gate (flag if another ridge of similar strength, smaller/larger >= 0.5, is within 5 voxels)
| | wrong sheet at 2 voxels | flagged |
|---|---|---|
| no gate | 4.2% | 0% |
| Al's gate | 2.7% | 8.4% |
It helps but does not reach near zero.

## 2. Tight-wrap stress test (bottom 15% of local sheet spacing, 5 voxels or less)
| | wrong sheet at 1 voxel | at 2 voxels |
|---|---|---|
| all points | 1.7% | 4.2% |
| tight wraps | 8.7% | 19.9% |
The fixed 2-voxel cap does not hold where sheets are close. A label already ~1 voxel off plus a 2-voxel push
puts it closer to the neighboring sheet.

## 3. What does work: Al's gate plus a cap that shrinks with spacing
Never move a label more than 0.3 of the gap between the two nearest sheets, and keep Al's gate.
| | wrong sheet at 1 voxel | at 2 voxels | flagged (2-voxel push) |
|---|---|---|---|
| all points | 0.0% | 0.3% | 30% |
| tight wraps | 2.7% of the few kept | 17.9% of the few kept | 93% |
In tight wraps the tool now refuses almost everything (93% flagged), so about 1.3% of tight-wrap points end
up on the wrong sheet in total. On real (unshifted) labels the gates flag far less, because most real errors
are small: sample 1 had 1.9% flagged as "sheets too close".

These defaults (gap_frac 0.3, close_gap 5, close_ratio 0.5) are now built into snap_labels.py.
