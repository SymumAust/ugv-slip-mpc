# MPC imitation learning with a predictive safety filter for orchard path tracking of a skid-steer UGV

Term project for MO89905 (Prof. Kyunghwan Choi, KAIST, Fall 2026), MD SYMUM HOSSAIN (20264789).
A tuned nonlinear MPC is imitated by a small network (24-64-64-2) that runs with a predictive safety
filter, on a leave-one-drive-out benchmark built from real Clearpath Jackal drives of the public
CitrusFarm dataset. The report is submitted as a separate PDF. Video: https://youtu.be/u9YQu48l_sI

## Run the final controller locally

Python 3.10 or newer. No internet or online AI service is needed: paths, calibration, trained
networks and the chosen candidates are all in this repository.

```bash
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_controller.py                         # final network + filter, fold 05 test drive (~15 s)
python run_controller.py --all                   # all 9 held-out runs of the report (~3-5 min)
python run_controller.py --fold 02 --drive 01    # one fold (02/04/05), one path (test/01/03)
python run_controller.py --method final_nn       # the network without the filter
python run_controller.py --method mpc_tuned      # the teacher MPC (CasADi + IPOPT, slower)
```

Each run prints completion, max and RMS lateral error, corridor and rate violations and the
controller time, next to the same numbers from `results/final/main.csv` (Table I of the report),
and says whether the tracking results are identical. Controller times depend on the machine.

| What | Where |
|---|---|
| Final networks (one per fold) | `models_tuned_aug/rls48_<fold>_k<candidate>.json`, candidates in `results/final/candidates.json` |
| Network policy (Δu output) | `policy.py` |
| Predictive safety filter | `safety_filter.py` |
| Skid-steer simulator, reference paths | `sim.py`, `data/paths/` |
| Teacher MPC and its tuning | `mpc.py`, `teacher.py`, `tune_mpc.py` |
| Training: BC, DAgger, filter-DAgger, synthetic paths, validation, fine-tuning | `imitation.py`, `dagger.py`, `dagger_filter.py`, `synth_paths.py`, `validate.py`, `rl_finetune.py` |
| Full evaluation (all tables of the report, ~1 h) | `UGV_TEACHER=tuned UGV_AUG=1 python final_eval.py` |
| Results behind every number of the report | `results/final/`, `results/diag_output_seeds/` |

Retraining from scratch (`rerun_all.sh`) needs `pip install -r requirements-train.txt` (PyTorch) and the training data in `data/` of the
GitHub repository (https://github.com/SymumAust/ugv-slip-mpc).

---

## History: the original slip-residual feasibility study

Term project for MO89905 (Prof. Kyunghwan Choi, KAIST, Fall 2026): learning-based control of a Clearpath Jackal driving in citrus orchards, using the public CitrusFarm dataset.

**Current stage: go/no-go feasibility check.** Before any MPC work, we test whether a learned slip residual predicts the robot's 1–2 s motion clearly better than nominal kinematics and a calibrated physics (ICR) slip model. The rules are fixed in advance in [`PLAN.md`](PLAN.md).

## Layout

```
PLAN.md                  pre-registered decision rules (+ amendments log)
extract.py               raw bags -> data/processed/<drive>/ (small, committed)
feasibility.py           slip computation, models, rollout errors, verdict
selftest_synthetic.py    fake drives with a known slip model, to test the pipeline
config.json              drives, fields, GPS lever arm, paths
data/processed/          compact extracts of odometry, IMU, GPS (committed)
results/                 decision.md, tables, figures from the real run (committed)
docs/                    detailed run instructions, self-test example outputs
```

## Workflow

```bash
pip install -r requirements-train.txt   # includes rosbags and scikit-learn
# 1. download raw bags outside the repo (see docs/feasibility_README.md), set data_root in config.json
python extract.py --config config.json            # writes data/processed/, then commit it
# 2. set lever_arm_xy in config.json from the calibration files
python feasibility.py --config config.json        # writes results/, then commit it
```

Once `data/processed/` is committed, anyone who clones the repo can rerun step 2 without the raw bags.

## Timeline

| Date | Milestone |
|---|---|
| Nov 18 | Feasibility verdict |
| Nov 22 | Proposal due |
| Dec 13 | Final report + runnable controller |
| Dec 15 | Individual Q&A |
