# TF22-jl-xp1 — Image Processing Project

## Overview
Python image processing of paired Ref/Trans images (likely reflected vs. transmitted light) for
TF22 samples. Runs on Ubuntu 26.04, Python 3.14.

## Data
- Location: `data/crop-xp/` = 39 JPEGs: 20 originals + 19 `_edit.jpg` (no edit for `25.6B-Ref`); treat as
  **read-only raw data**; never modify or overwrite. Work ONLY in `data/crop-xp`.
- `data/orig/` (40 files incl. one `.tif`) must be LEFT UNTOUCHED (user instruction). It contains
  `TF22-24-PIST1-25.6B-Ref_0001_edit.tif`, probably the missing edit; ask the user before reading anything there.
- Format: RGB JPEG, 1716 x 2464 px (portrait)
- Naming: `TF22-<run>-<PISTn>-<value><letter>-<Ref|Trans>_0001.jpg`
  - e.g. `TF22-24-PIST1-29.5A-Ref_0001.jpg` -> run 24, PIST1, 29.5, replicate A
  - Each sample has a `Ref` and `Trans` pair; samples: PIST1 (25.6B, 29.5A/B/C), PIST2 (29.0A/B/C), PIST3 (28.9A/B/C)
- Note: the meaning of the numeric value (e.g. 29.5) and Ref/Trans is inferred from names; confirm with the user.

## Directory layout
```
data/crop-xp/     raw input images (read-only)
src/tf22/         reusable package code (loading, filtering, measurement)
scripts/          runnable entry-point scripts (CLI)
notebooks/        exploratory work
tests/            pytest tests
output/           generated results (gitignored): processed/, figures/, tables/
```

## Environment
- Virtualenv lives at `~/.venvs/tf22` (outside the project: the project drive is NTFS, which handles venvs badly).
  Activate: `source ~/.venvs/tf22/bin/activate`, or call `~/.venvs/tf22/bin/python` directly.
- Installed (Python 3.14): numpy, pillow, scipy, scikit-image, opencv-python-headless, matplotlib, pandas
  (see `requirements.txt`).
- Do not pip install into the system Python (PEP 668).
- Rebuild the venv on a new machine: `sudo apt install -y python3.14-venv` (needs the user: sudo cannot prompt
  inside Claude Code), then `python3 -m venv ~/.venvs/tf22 && ~/.venvs/tf22/bin/pip install -r requirements.txt`.
- `output/` is gitignored; regenerate it with the commands in "Regenerate outputs" below.

## Working agreement
- Work in small steps; report after each. Do not chain several actions without checking in.
- If something needs sudo or fails, stop and tell the user instead of trying workarounds.

## End-of-session transcript (do this whenever the user says we are wrapping up)
Purpose: a cumulative record of what was done and which decisions were made, for collaborators coming up to
speed. It lives in `TF22-jl-xp1-2026-12-18-122242.txt` in the project root (tracked in git). It will overlap with
`docs/experiment-log.md` and `CLAUDE.md`; that is fine.
- Claude cannot produce a verbatim transcript itself; only the user's `/export` command can. So at wrap-up:
  1. Ask the user to run `/export` and tell Claude the path of the file it wrote.
  2. Append that export to the cumulative file (never overwrite it), preceded by a header line such as
     `===== Session N, appended YYYY-MM-DD =====`. If the new export starts with text that is already in the
     cumulative file (the same session was exported earlier), append only the new tail (compare first, e.g. with
     `cmp`/`diff`), not the whole thing again.
  3. If the user cannot or does not want to export, append a condensed record instead (what was asked, what was
     decided, results with numbers, what is still open), clearly labelled as a summary and not a transcript.
  4. Remove the extra export file only if the user agrees; then offer a git commit (do not commit unasked).
- Only the cumulative file is the shared transcript; additional timestamped exports in the root are scratch.
- Session 1 (2026-12-17/18) is appended in full up to its wrap-up `/export` (the original 12:22 export plus the
  tail added at wrap-up). Only the last few turns after that final export (the commit itself) are not in it.

## Open questions (ask ALL of these again at the START of every session until answered)
Some need a collaborator (someone who made the samples or did the manual edits), so ask the user whether they
can relay them. When one is answered, record the answer and date here and in `docs/experiment-log.md`, then
remove it from this list. All are OPEN as of 2026-12-18.
1. What do "Ref" and "Trans" mean in the file names (reflected vs transmitted light?) and what does the number
   (29.5, 29.0, 28.9, 25.6) mean? What is the end goal (leaf/needle area measurement?). [user / collaborator]
2. May Claude read, read-only, `data/orig/TF22-24-PIST1-25.6B-Ref_0001_edit.tif` to score the held-out image?
   How do `data/orig` and `data/crop-xp` relate (is crop-xp a crop of orig)? [user]
3. Does the real manual edit also whiten the pale rim around each circular window? Which rules did the
   editor follow for what counts as a shadow? [collaborator who made the edits]
4. What should the final deliverable be (edited JPEGs written where, which format, naming)? [user]
5. What did the user see in `output/compare/*_compare.png` (what looks wrong or right)? [user]

## Edit task (goal of the project)
Goal: learn to reproduce the edits in the `*_edit.jpg` files from the matching originals.
- Data: 19 original/edit pairs (`<name>_0001.jpg` -> `<name>_0001_edit.jpg`); `TF22-24-PIST1-25.6B-Ref` has
  no edit and is the held-out test case.
- Images are scans: white paper, two cream cards (labelled X and Y), each with a circular window containing
  green leaf strips; grass blades stick out the sides; scale bars (1/5/10 cm) at the bottom.
- Edit and original have identical dimensions, so there is no crop/resize/registration.
- Observed on `TF22-26-PIST3-28.9C-Trans` (one image only, not yet verified across all pairs): inside each
  circular window the greyish-cream gaps between leaf strips are set to pure white; green strips are
  unchanged. Differences elsewhere are small (mean abs diff ~1.5, mostly JPEG recompression).
- Hypothesis: preparation for measuring leaf area (green vs. white within a window of known size).
- **Domain knowledge (from user):** the "leaf strips" are PINE NEEDLES laid parallel across each window.
  The manual edits used this knowledge: they removed the shadows of the needles and other artifacts of
  photographing the sample cards (the gaps between needles), keeping needles only. So the rule is about
  "is this a needle?" (long, thin, roughly horizontal structures), not about pixel color alone.
- Measured so far (all 19 pairs, circle windows only): Trans window radius ~51 px, Ref ~62 px; 8-30% of window
  pixels are whitened (denser needles -> less). Single-pixel color rules separate whitened vs kept pixels
  only ~85% accurately, so a spatial/contextual rule is needed.

## Resume here (written at the end of session 1, 2026-12-18)
- Read `docs/experiment-log.md` first: full findings, metric definitions, dead ends, open questions, next steps.
  Throwaway experiment scripts are in `scripts/exploration/` (see its README).
- State: working prototype (windows -> bands -> shadow-based whitening), tolerant F1 0.925 / strict 0.724 on the
  19 scored pairs. Nothing is a finished deliverable yet; no tests exist; no train/test split.
- First action next session: ask the user the "Open questions" listed above (all of them, again), before any work.
- Regenerate outputs (all read-only on `data/`, write to `output/`):
  - `~/.venvs/tf22/bin/python -I scripts/eval_whiten_local.py --input data/crop-xp --output output`
    (scores, `output/compare/*_compare.png`, `output/processed/*_pred.png`)
  - `~/.venvs/tf22/bin/python -I scripts/check_windows.py --input data/crop-xp --output output/tables`
  - `~/.venvs/tf22/bin/python -I scripts/eval_bands.py --input data/crop-xp --output output/tables`
  - `~/.venvs/tf22/bin/python -I scripts/draw_windows.py --input data/crop-xp --output output/figures`
- The user runs Claude Code in manual/default permission mode on purpose (wants to intervene). Do not switch to
  chaining actions or working around failures; stop and say what is needed.

## Prototype pipeline (status)
All code reads only the originals for prediction; `*_edit.jpg` is used only for scoring.
- `src/tf22/windows.py` `find_windows(rgb)`: finds the two circular windows from the original alone
  (green mask -> close -> fill -> large opening -> round components, roundness >= 0.85, r 40-72 px).
  Result: both windows found in all 20 images; center error vs edit-derived circles mean 0.9 px, max 3.3 px.
  Radius: Trans ~50, Ref ~62 px. Check: `scripts/check_windows.py`, overlay: `scripts/draw_windows.py`.
- `src/tf22/bands.py` `detect_bands(rgb, win)`: levels the needles (tilt search +-15 deg in 0.5 deg steps;
  was +-6, which failed on `29.5B-Trans` w0 whose true tilt is ~-9.5 deg; now no window hits the limit)
  and finds gap bands as peaks in the row-mean greenness profile.
  Score vs edit (38 windows, +-2 px): precision 0.925, recall 0.936 (~12 true bands per window,
  ~2.3-2.5 rows thick). Check: `scripts/eval_bands.py`.
- `src/tf22/whiten.py` `whiten_mask(...)`: whitens pixels in band rows with smoothed greenness <= thr.
  Best of a small grid (thr=22, expand=0, r_pad=0): pixel F1 0.66 strict, 0.885 with 1 px edge tolerance
  (plain per-pixel threshold baseline: 0.63 / 0.85). Settings were chosen on the same pairs they were scored
  on (no train/test split yet), so this is optimistic. Eval: `scripts/eval_whiten.py` (writes
  `output/processed/*_pred.png`, `output/tables/whiten_grid.csv`, `output/figures/whiten_examples.png`).
- Findings after studying the worst windows and error decomposition (scratch scripts, thr=22, expand=0):
  - Adaptive per-window threshold (original-only rules, leave-one-image-out) gains only ~+0.01 F1tol
    (0.885 -> 0.895); even the per-window oracle threshold reaches just 0.903. Threshold is NOT the bottleneck.
  - Using the TRUE gap rows (taken from the edit, an oracle) with the pixel threshold: F1 0.704 / F1tol 0.918.
    True rows and whiten the WHOLE row (no threshold): 0.731 / 0.948 (best). So the editor works at the
    band/row level, and the color threshold inside a correct band hurts.
  - Whole-row whitening with DETECTED bands is worse (0.576 / 0.832, precision 0.415): my detected bands are
    too thick (mean vertical run 3.8 px vs 2.3 px in the real edit) and strokes too long (35 px vs 24 px).
  - Horizontal closing of the strokes changes nothing (0.885), so continuity is not the issue.
  - Failure modes seen: pale blue-green needle edges treated as gap (29.5 scans); faint low-contrast gaps in
    29.0C scans; some bands placed/thickened wrongly.
- **Current best method: shadow removal** (`whiten_mask_local` in `src/tf22/whiten.py`, run by
  `scripts/eval_whiten_local.py`). User guidance: whole-row whitening is NOT wanted, and the hand edits remove
  needle SHADOWS, so where there is no shadow nothing is whitened. Rule: only the band peak row +-1 (3 rows);
  a pixel is whitened only if (a) its smoothed greenness is <= the needle level just above/below the band at
  the same position along it (local-neighborhood test, delta=0), and (b) it is a real shadow, i.e. not already
  near-white (min(R,G,B) < 225).
  Score (38 windows): strict precision 0.701, recall 0.747, F1 0.724; with 1 px edge tolerance
  precision 0.930, recall 0.920, F1 0.925. (Tolerant precision = predicted pixels within 1 px of a truly whitened
  pixel; tolerant recall = truly whitened pixels with a prediction within 1 px.)
  Previous global-threshold method: strict F1 0.659, tolerant P 0.867 / R 0.903 / F1 0.885;
  with the shadow test off: strict F1 0.700, tolerant F1 0.931. Leave-one-image-out
  picks the same setting in every fold. Larger delta (stricter neighbor test) hurt. Settings were still chosen on
  the same 19 pairs they are scored on, so slightly optimistic.
- Results to inspect by eye: `output/compare/<name>_compare.png` (original | prediction | real edit, 3x zoom;
  the held-out `25.6B-Ref` shows original | prediction only) and `output/processed/<name>_pred.png`
  (full-size predictions). `output/figures/whiten_examples.png` is from the OLD method (stale).
- Known remaining issues: detected bands still thicker than the editor's in some windows; one-pixel steps in a
  band from the tilt correction; whether the real edit whitens the pale window rim is unchecked; no proper
  train/test split; the held-out `25.6B-Ref` has no edit so cannot be scored (judge by eye).
- Run scripts with `~/.venvs/tf22/bin/python -I scripts/<name>.py --input data/crop-xp --output output[/tables]`.

## Conventions
- Pair images by stripping `-Ref_`/`-Trans_` from the filename; keep a helper for this in `src/tf22/`.
- Write all results to `output/`; never into `data/`.
- Scripts take input/output paths as arguments (no hardcoded absolute paths).
- Use scratchpad/temp dirs for throwaway experiments, not the project tree.
- Keep images as numpy arrays (H, W, C), uint8 on load; convert to float32 for processing.

## Commands
- Run tests: `pytest tests/`
- Run a script: `python scripts/<name>.py --input data/crop-xp --output output/processed`

## Notes
- The project dir is on removable media (/run/media/langley/CORSAIR/...), also reachable via
  /home/langley/lab/corsair-lab/Jack/TF22-jl-xp1.
- Not a git repository yet.
