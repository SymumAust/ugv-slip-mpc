# Visualisation

* `ugv_comparison.mp4` — 75 s comparison video (1280×720, 30 fps): three driving scenes
  (fold 02 / path 01: MPC vs filter-DAgger last round vs final; fold 05 / path 01: the hardest case;
  adversarial command with and without the safety filter), compute-time bars, and the key numbers.
* `dashboard/index.html` — the page of the interactive comparison dashboard (Claude Data artifact);
  it reads `results/final/{main,timing,robust,failure}.csv`, `results/validation_tuned_aug/summary.csv`,
  `results/rl_tuned_aug_s48/selection.csv` and `results/final/mpc_validation.csv` unchanged.

Re-make the video:

```bash
PYTHONPATH=. UGV_TEACHER=tuned UGV_AUG=1 python viz/simulate_scenes.py   # ~5 min, writes viz/data/
PYTHONPATH=. python viz/make_video.py --preview                          # optional: PNG frames in viz/preview/
PYTHONPATH=. python viz/make_video.py                                    # ~1.5 min -> viz/ugv_comparison.mp4
```

The re-simulation reproduces `results/final/main.csv` exactly (e.g. 0.6742 m for filter-DAgger last round on
fold 02 / path 01); the end card reads `report/numbers.json`, so the video and the report use the same numbers.
