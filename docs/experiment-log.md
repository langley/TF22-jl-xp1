# Experiment log (session of 2026-12-17/18)

Purpose: remember what was tried, what the numbers were, what failed, and what to do next, so a new
session can resume without the original conversation. Stable project rules live in `CLAUDE.md`; this file is
the detailed history. The throwaway scripts behind the numbers are in `scripts/exploration/`.

## Goal
Learn to reproduce the manual edits in `data/crop-xp/*_0001_edit.jpg` from the matching originals
(`*_0001.jpg`). The images are scans of two cream cards (labelled X and Y) per sheet; each card has a circular
window filled with parallel PINE NEEDLES. The manual edit removes the needles' SHADOWS and other photographic
artifacts in the gaps between needles (paints them white). Where there is no shadow nothing is changed.
The user does NOT want whole-row whitening.

## Data facts
- `data/crop-xp/`: 39 files = 20 originals + 19 edits. `TF22-24-PIST1-25.6B-Ref_0001_edit.jpg` does not exist
  there, so that image was treated as the held-out, unscorable case.
- `data/orig/`: 40 files (39 jpg + 1 tif). It includes `TF22-24-PIST1-25.6B-Ref_0001_edit.tif`, i.e. probably the
  missing edit. NOT used or opened: the user said `data/orig` must be left untouched and work stays in
  `data/crop-xp`. Ask the user before reading it (see open questions).
- All images 1716 x 2464 RGB; an edit has the same size as its original (no crop/resize/registration).
- Mean abs diff between an original and its edit is only ~1.5 (mostly JPEG recompression); the real change is
  local to the two windows. Changed pixels: diff > 30 (max over channels).
- Windows: Trans radius ~50 px, Ref radius ~62 px. 8.5-30% of window pixels are whitened (less when needles are
  denser; lowest in `29.0C` and `28.9B`).

## Chronology of findings
1. **Pixel color alone is not enough.** Best single-feature global threshold separating whitened from kept
   pixels (all windows): saturation <= 44 -> 85.8%; G - max(R,B) <= 12 -> 85.3%; R-G >= -12 -> 85.3%;
   brightness >= 200 -> 84.4%. (`exp_02`)
2. **Spatial features.** Greenness averaged horizontally (31 px) 83.2% vs raw 82.1%; averaged vertically only
   67.4%, confirming the needles are horizontal. Whitened regions are thin horizontal runs: mean horizontal run
   24.3 px (median 16), mean vertical run 2.3 px (median 2). Best threshold per window still only 84.3%. (`exp_03`)
3. **Band-level view works.** After leveling the needles, gaps are ~12 bands per window, ~2.5 rows thick (median 2).
   Peaks in the row-mean greenness profile match the real bands: precision 0.935 / recall 0.935 (+-2 px).
   Row-level accuracy 84.4% strict, 94.1% with +-1 row tolerance -> most "error" is edge placement. (`exp_04`)
4. **Window detection from the original alone** (`src/tf22/windows.py`): first version took the 2 largest green
   blobs and failed on 7 windows (false blobs = bundles of needles sticking out the card side, x ~550-740).
   Fix: require roundness >= 0.85 and radius 40-72 px. Now 40/40 windows found; center error vs edit-derived
   circles mean 0.9 px, max 3.3 px. Detected radius is 1-3 px smaller than the edit-derived one (my edit-derived
   circle is slightly inflated by the 12 px dilation trick, not a known real gap).
5. **Bands module** (`src/tf22/bands.py`): tilt search first +-6 deg (failed on `29.5B-Trans` w0, true tilt ~-9.5),
   widened to +-15 deg. Bands: precision 0.925 / recall 0.936 (446 true bands).
6. **First whitening** (`whiten_mask`, global greenness threshold inside detected band rows): best thr=22,
   expand=0 -> strict F1 0.659, F1 with 1 px tolerance 0.885 (P 0.867 / R 0.903 tolerant). Plain per-pixel
   threshold baseline: 0.63 / 0.85.
7. **Worst windows** (scores per window, tolerant F1 median 0.889, p10 0.831, worst 0.768): tilt failure (fixed in 5);
   over-whitening of pale blue-green needle edges in the 29.5 and 25.6B scans (I whitened 40-50% vs real
   24-32%); faint low-contrast gaps in `29.0C` scans; `29.5A-Ref` w0 mostly misplaced bands.
8. **Adaptive threshold is not worth it.** Original-only per-window rules with leave-one-image-out: best 0.895
   tolerant F1 (vs 0.885 global); even an oracle per-window threshold only 0.903. Best per-window threshold
   correlates +0.74 with the window's gap level but F1 is flat near the optimum. (`exp_06`)
9. **Error decomposition** (thr 22, expand 0): A detected bands + threshold 0.659/0.885; B true bands + threshold
   0.704/0.918; C detected bands whole rows 0.576/0.832; D true bands whole rows 0.731/0.948 (oracle, partly
   circular); horizontal closing of strokes changed nothing. My detected bands were too thick (mean vertical run
   3.8 px vs 2.3 px real) and strokes too long (35 px vs 24 px; 15.3 vs 19.8 components/window). (`exp_07`)
10. **Shadow-based method (current best)** (`whiten_mask_local`, `scripts/eval_whiten_local.py`): band narrowed to
    peak row +-1; a pixel is whitened only if its smoothed greenness <= the needle level just above/below the band
    at the same horizontal position (delta=0) AND it is a real shadow (min(R,G,B) < 225; already-white pixels are
    left alone). Scores over 38 windows:
    - strict: precision 0.701, recall 0.747, F1 0.724
    - 1 px tolerance: precision 0.930, recall 0.920, F1 0.925
    - shadow test off: strict F1 0.700, tolerant F1 0.931 (not used: user rule is "no shadow -> no whitening")
    - leave-one-image-out picks the same setting in every fold; larger delta hurt.
    `29.5B-Trans` (the earlier failure) now matches the real edit closely by eye.

## Metric definitions (so numbers are comparable)
- Truth T: `max |orig - edit| > 30`, inside the window circle grown by 2 px.
- Prediction P: pixels my method would set to white.
- Strict P/R/F1: plain pixel overlap. Tolerant: predicted pixel correct if within 1 px (one binary dilation) of a
  truth pixel; truth pixel found if within 1 px of a predicted pixel.
- Windows come from `find_windows(original)`; the edit is only ever used for scoring/visualisation.
- All parameter choices were made on the same 19 pairs they are scored on (no real train/test split yet).

## Dead ends / things that did not help
- Global or per-window color thresholds (pixel color alone): ~85% accuracy ceiling.
- Per-window adaptive thresholds: +0.01 at best.
- Horizontal closing / stroke smoothing: no effect.
- Whole-row whitening: rejected by the user (and worse with detected bands).

## Open questions for the user
1. What do "Ref" and "Trans" mean (reflected vs transmitted light?) and what does the number in the name
   (29.5, 29.0, 28.9, 25.6) represent? Is the end goal leaf-area / needle measurement?
2. May we read `data/orig/TF22-24-PIST1-25.6B-Ref_0001_edit.tif` (read-only) to score the held-out image? What is
   the relationship between `data/orig` and `data/crop-xp` (is crop-xp a crop of orig)?
3. Does the real edit whiten the pale rim around each window? (never checked)
4. Should the final deliverable be edited JPEGs written next to / in place of predictions in `output/`?

## Suggested next steps
1. Look at `output/compare/*_compare.png` (regenerate first, see CLAUDE.md) and report what looks wrong.
2. Calibrate band thickness (still thicker than the editor's in places) and fix 1-pixel steps from the tilt
   correction (maybe resample once instead of rotating the mask back).
3. Check the window rim handling; try `r_pad` in the shadow-based method.
4. Build a proper train/test split (e.g. fit on PIST1+PIST2, test on PIST3) and report held-out scores.
5. Add pytest tests in `tests/` (windows found == 2 per image, bands module, mask shapes) and a single predict
   CLI (`scripts/predict.py`) that writes edited JPEGs.
6. If question 2 allows it, score `25.6B-Ref`.
