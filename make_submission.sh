#!/usr/bin/env bash
# Build the zip for the course submission: everything needed to run the final controller and to check
# the report's numbers. Training data (data/dagger*, data/imitation*), raw IMU extracts, the archive and the video
# sources stay on GitHub (https://github.com/SymumAust/ugv-slip-mpc) to keep the email small.
set -euo pipefail
OUT=${1:-MO89905_20264789_HOSSAIN_code.zip}
rm -f "$OUT"
git ls-files | grep -v -E '^(archive/|viz/|data/(dagger|imitation)|data/processed/.*/imu)' | zip -q -@ "$OUT"
echo "wrote $OUT ($(du -h "$OUT" | cut -f1), $(unzip -l "$OUT" | tail -1 | awk '{print $2}') files)"
