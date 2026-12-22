# snap_labels: snap Vesuvius surface labels onto the papyrus sheet

Surface labels in the Vesuvius Challenge data are drawn by hand or by models, and many sit a little off the
sheet they belong to. On the public `surfaces/kaggle` crops we measured a median offset of 1 voxel between the
center of the label layer and the center of the papyrus sheet in the CT, with about 18% more than 2 voxels off.
The offsets come in patches, so this is real misplacement, not noise (see `results/RESULTS_label_snapping.md`).

`snap_labels.py` moves each label patch onto the sheet center when the evidence is clear and the move is small,
and writes a review mask for everything it will not touch.

## What it does
1. Finds the sheet direction at every label voxel: the CT's own direction where the CT shows a clear sheet
   that faces the same way as the label, and the label layer's direction elsewhere.
2. Reads the CT along that direction and finds the nearest strong brightness ridge (the sheet center).
3. Smooths the needed correction along the sheet so whole patches move together, then checks it again.
4. Moves the label only if all of these hold:
   - the move is at most 2 voxels (`--max-shift`),
   - the move is at most 0.3 of the gap to the next sheet (`--gap-frac`),
   - no second sheet of similar strength sits within 5 voxels (`--close-gap`, `--close-ratio`).
5. Rebuilds the label by warping it, so its thickness and volume stay the same (within about 0.5%).
   Unlabeled voxels (value 2) are never changed.

## Review mask (`--flags`)
- 1: the label needs a move larger than the cap
- 2: no clear sheet in the CT here
- 3: two sheets too close to tell apart

## Usage
```
python snap_labels.py image.tif label.tif snapped_label.tif --flags flags.tif --report report.json
python make_figure.py image.tif label.tif snapped_label.tif flags.tif figure.png [z]
```
Needs numpy, scipy and tifffile (plus zarr for .zarr paths). Inputs and outputs can be TIFF files or Zarr /
OME-Zarr stores. About 40 seconds per 320^3 crop on one CPU core, no GPU.
Label values follow the challenge data: 1 = surface, 0 = background, 2 = unlabeled.

## How it was tested
- Tuned only on kaggle samples 1 to 16. Checked unchanged on samples 17 to 56.
- Synthetic test: labels pushed 1 to 4 voxels off along the sheet, then snapped (`tests/snap_test.py`,
  `tests/gate_test.py`). With the safety gates on, 0.3% of 2-voxel pushes land on the wrong sheet on held-out data.
- Real labels: share of label voxels sitting on dark space between sheets, before and after (`tests/eval_heldout.py`).
- Full numbers: `results/RESULTS.md` (held-out tool results), `results/RESULTS_gates.md` (safety gates), `results/RESULTS_label_snapping.md` (the problem).
- Data: `surfaces/kaggle/{images,labels}` in the scrollprize/datasets bucket on Hugging Face.

## Limits
- "Sheet center" means the CT brightness ridge, found by the same kind of ridge finder the tests use, so part
  of the test is self-consistent. The brightness check is a plain outside check but also favors ridges.
- Not yet shown to improve a trained surface model (that needs a GPU training run).
- Where sheets are 5 voxels apart or closer, the tool refuses about 93% of moves on purpose.

## Example
![Before and after on held-out sample 21](figures/sample_00021_zoom.png)
Red is the original label, green the snapped label. Colors in the right panel show what was left for review.

## Files
- `snap_labels.py`: the tool (command line and Python function `snap_labels`)
- `make_figure.py`: before and after pictures
- `tests/`: the kill test, the safety-gate test, the held-out evaluation and the offset measurements
- `results/`: written results and raw numbers
- `figures/`: example pictures

## How it relates to other shared tools
The 2026 open problems page names label snapping as a proposed direction for label quality. Other community
tools repair traced meshes or segments (for example winding repair and segment surface refinement) or audit
published predictions. We did not find one that snaps voxel training labels onto the sheet and writes a review
mask, but we have not run a side by side comparison with those tools.

## Data
All tests use the public `surfaces/kaggle` crops from the Vesuvius Challenge (scrollprize.org/data), licensed
CC BY-NC 4.0. The pictures in `figures/` show that CT data, so they stay under CC BY-NC 4.0 and are not covered
by this repository's MIT license. If you use the data, cite the dataset as scrollprize.org/data asks.

## License
Code: MIT, see LICENSE. Figures: CC BY-NC 4.0, as above.
