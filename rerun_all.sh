#!/usr/bin/env bash
# Re-run the pipeline on the arc-length reference paths (after the paths.py fix of 2026-11-29).
#
#   ./rerun_all.sh            core:  paths, simulator and MPC tests, MPC tuning, the tuned-teacher
#                                    pipeline (BC -> DAgger -> filter-DAgger), filter tests  (~7-8 h)
#   ./rerun_all.sh current    extra: the current-teacher pipeline, for the teacher comparison (~3 h)
#   ./rerun_all.sh aug        the tuned-teacher pipeline with synthetic training paths (~6-8 h)
#   ./rerun_all.sh rl         choose the round on the validation paths, then RL fine-tuning (~1 h)
#   ./rerun_all.sh rl48       RL fine-tuning with 48 synthetic training paths (~1-1.5 h)
#   ./rerun_all.sh final      final evaluation: all methods, robustness, failure cases (~1-1.5 h)
#
# Resumable: every finished stage leaves a stamp in .stamps/ and is skipped next time; a stage that
# was interrupted starts again (tune_mpc and the data collection inside a stage reuse finished runs).
# Each stage's output is also written to logs/<stage>.log.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .stamps logs

stage() {
  local name=$1; shift
  if [ -f ".stamps/$name" ]; then echo "== $name: already done, skipped"; return; fi
  echo "== $name: started $(date '+%H:%M:%S')"
  "$@" 2>&1 | tee "logs/$name.log"
  touch ".stamps/$name"
  echo "== $name: finished $(date '+%H:%M:%S')"
}

tuned() { UGV_TEACHER=tuned "$@"; }
tuned_aug() { UGV_TEACHER=tuned UGV_AUG=1 "$@"; }

clean() {
  # caches of the old paths must not be reused (data collection skips files that exist)
  rm -rf data/imitation* data/dagger* models models_tuned results/mpc_tuning config/mpc_weights.json \
         results/imitation* results/dagger* results/mpc results/filter results/sim
}

if [ "${1:-core}" = "core" ]; then
  stage 00_clean        clean
  stage 01_paths        python paths.py
  stage 02_test_sim     python test_sim.py
  stage 03_test_mpc     python test_mpc.py
  stage 04_tune_mpc     python tune_mpc.py
  stage 05_tuned_bc     tuned python imitation.py
  stage 06_tuned_dagger tuned python dagger.py
  stage 07_tuned_dfilt  tuned python dagger_filter.py
  stage 08_tuned_filter tuned python test_filter.py
  echo "core re-run complete"
elif [ "$1" = "current" ]; then
  [ -f .stamps/08_tuned_filter ] || { echo "run the core stages first"; exit 1; }
  stage 10_current_bc     python imitation.py
  stage 11_current_dagger python dagger.py
  stage 12_current_dfilt  python dagger_filter.py
  echo "current-teacher re-run complete"
elif [ "$1" = "aug" ]; then
  [ -f .stamps/08_tuned_filter ] || { echo "run the core stages first"; exit 1; }
  stage 20_synth_paths  python synth_paths.py
  stage 21_aug_bc       tuned_aug python imitation.py
  stage 22_aug_dagger   tuned_aug python dagger.py
  stage 23_aug_dfilt    tuned_aug python dagger_filter.py
  echo "augmented re-run complete"
elif [ "$1" = "rl" ]; then
  [ -f .stamps/23_aug_dfilt ] || { echo "run the aug stages first"; exit 1; }
  stage 30_val_paths    python synth_paths.py
  stage 31_validate     tuned_aug python validate.py
  stage 32_rl           tuned_aug python rl_finetune.py
  echo "validation and RL complete"
elif [ "$1" = "rl48" ]; then
  [ -f .stamps/31_validate ] || { echo "run the rl stages first"; exit 1; }
  stage 40_synth48      python synth_paths.py
  stage 41_rl48         tuned_aug python rl_finetune.py
  echo "RL with 48 synthetic paths complete"
elif [ "$1" = "final" ]; then
  [ -f .stamps/41_rl48 ] || { echo "run the rl48 stages first"; exit 1; }
  stage 50_final        tuned_aug python final_eval.py
  echo "final evaluation complete"
else
  echo "usage: ./rerun_all.sh [core|current|aug|rl|rl48|final]"; exit 1
fi
