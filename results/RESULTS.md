# snap_labels held-out results (Dec 13, 2026)

Settings frozen after tuning on kaggle samples 1-16. Checked on samples 17-56 (40 crops, 320^3 each),
which the tool never saw. Raw numbers: eval_heldout_results.json. Script: tests/eval_heldout.py.

## Real labels (40 crops)
| | before | after |
|---|---|---|
| label voxels sitting on empty space between sheets (below the crop's Otsu threshold) | 40.5% | 34.5% |
| mean CT brightness under the label (fraction of the crop's 99th percentile) | 0.552 | 0.590 |
- Better on every one of the 40 crops for both measures. Relative drop in labels on empty space: 15%.
- Label volume changes by +0.35% on average (largest 0.69%), so labels keep their thickness.
- Where each label voxel ended up: 17% already on the sheet, 33% moved (29% on their own evidence, 4% following
  their neighbors), 12% flagged as needing a move over the cap, 39% flagged as no clear sheet in the CT,
  3% flagged as two sheets too close to tell apart. So about half the label is left for a person to check.
- About 50 seconds per crop on one CPU core.

## Synthetic pushes (20 crops): labels pushed off along the sheet, then snapped
| push | overlap with original, before snap | after snap |
|---|---|---|
| 1 voxel | 0.655 | 0.668 |
| 2 voxels | 0.227 | 0.274 |
| 3 voxels | 0.002 | 0.043 |
Overlap is Dice. Recovery is real but partial, because the tool only moves voxels it is sure of and leaves
the rest flagged. The point-level test (RESULTS_label_snapping.md, RESULTS_gates.md) is the stricter
check of whether a move lands on the right sheet: 0.3% wrong sheet at 2 voxels with the gates on.

## Tried and not adopted
Looser ridge threshold or weaker neighbor support cut the "no clear sheet" share only from 43% to 37-38% on
tuning crops, while raising other flags, so the defaults stay.

## Honest limits
- Brightness-based checks favor bright ridges, which is what the tool snaps to, so they are partly circular.
  The plain reading is still true: fewer labels sit on empty space.
- No proof yet that a surface model trained on snapped labels does better. That needs a GPU training run.
