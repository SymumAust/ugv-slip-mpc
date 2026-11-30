#!/usr/bin/env python3
"""
Which MPC teaches the networks (step 7a).

    UGV_TEACHER=current   (default) the hand-set weights of step 3; the original folders
    UGV_TEACHER=tuned     the per-fold weights chosen in step 7a (config/mpc_weights.json);
                          every data/model/result folder gets the suffix "_tuned", so nothing of the
                          current-teacher pipeline is overwritten and the two can be compared.

    UGV_TEACHER=tuned python imitation.py      (then dagger.py, dagger_filter.py the same way)
    UGV_TEACHER=tuned UGV_AUG=1 python ...      the same with synthetic training paths -> "_tuned_aug"
"""
import json
import os

import pandas as pd

import mpc

NAME = os.environ.get("UGV_TEACHER", "current")
if NAME not in ("current", "tuned"):
    raise SystemExit(f"UGV_TEACHER must be 'current' or 'tuned', not {NAME!r}")
# UGV_AUG=1: the training data of every fold also comes from the synthetic paths (synth_paths.py);
# folders get a further suffix "_aug". Evaluation is unchanged (real test drive and extra paths only).
AUG = os.environ.get("UGV_AUG", "0") == "1"
SUFFIX = ("" if NAME == "current" else "_tuned") + ("_aug" if AUG else "")
WEIGHTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config", "mpc_weights.json")


def tag(path):
    """Folder for this teacher: 'data/dagger' -> 'data/dagger_tuned' for the tuned teacher."""
    return path + SUFFIX


def weights(fold):
    if NAME == "current":
        return None
    return json.load(open(WEIGHTS_FILE))["per_fold"][fold]


def expert(model, fold, tau):
    """The MPC that labels data for this fold (model = the fold's calibration)."""
    return mpc.MPC(model["a"], model["b"], tau, weights=weights(fold))


def mpc_reference(fold, drive):
    """The teacher's own result on (fold, drive), for side-by-side tables and plots:
    current -> step 3 (results/mpc/summary.csv); tuned -> step 7a held-out runs (results/mpc_tuning/test.csv)."""
    if NAME == "current":
        m = pd.read_csv("results/mpc/summary.csv")
        return m[(m.controller == "mpc") & (m.drive == drive)].iloc[0]
    m = pd.read_csv("results/mpc_tuning/test.csv")
    return m[(m.controller == "mpc_tuned") & (m.fold == fold) & (m.drive == drive)].iloc[0]
