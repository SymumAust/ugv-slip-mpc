# Archive: results on the first reference paths (v1)

Everything in this folder was produced with the first version of `data/paths/*.csv` (copied here).
In those paths the progress coordinate `s` was the arc length *before* the final smoothing (up to
~20 % longer than the smoothed curve inside turns), and `kappa` was a Savitzky-Golay second
derivative over 5.1 m that understated the peak curvature of turns by 25-40 %. The controllers'
path-frame model (MPC, filter, network preview) therefore saw turns gentler than the geometry the
simulator measured e_y against. Found on 2026-11-29 while checking the differentiable model for
step 7b (torch rollout vs simulator: 12 mm apart over a 4 s turn; 1.3 mm after the fix).

The fixed paths (`paths.py`, `arclength_geometry`) re-parameterise the smoothed curve by its own
arc length and take kappa = d psi / d s of the same heading. All steps from 2 on were re-run.
These files are kept only for the before/after comparison and the development history.
