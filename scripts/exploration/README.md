# Exploration scripts (throwaway, kept for the record)

These were written during the first session as quick experiments and saved here so the numbers in
`docs/experiment-log.md` can be reproduced. They are NOT polished: several hardcode `data/crop-xp`,
and `exp_05` needs the env var `S` set to an output directory (it writes `worst.png` there).
The maintained code is in `src/tf22/` and `scripts/*.py`; the experiments here are superseded by it.

Run from the project root with the venv Python, for example:

    ~/.venvs/tf22/bin/python -I scripts/exploration/exp_07_error_decomposition.py

| script | what it tested | log entry |
|---|---|---|
| exp_01_locate_changed_regions.py `<dir>` | find the changed (windowed) regions from the edit diff | 4 |
| exp_02_pixel_color_compare.py `<dir>` | color/brightness of whitened vs kept pixels, best single threshold | 1 |
| exp_03_spatial_features.py `<dir>` | horizontally/vertically smoothed features, run lengths | 2 |
| exp_04_band_level_test.py `<dir>` | tilt estimate, gap bands, row-level and peak-based scores (hacky tolerance code) | 3 |
| exp_05_worst_windows.py | per-window scores, worst windows figure | 7 |
| exp_06_adaptive_threshold.py | original-only adaptive threshold rules, leave-one-image-out, oracle | 8 |
| exp_07_error_decomposition.py | true vs detected bands, whole rows, closing, stroke geometry | 9 |
| exp_08_tolerant_precision_recall.py | tolerant precision/recall, previous vs shadow-based method | 10 |

Note: exp_05..08 import `tf22` from `src/` and use the current `bands.py` defaults (tilt search +-15 deg),
so their numbers match the final log values, not the earlier +-6 deg versions.
