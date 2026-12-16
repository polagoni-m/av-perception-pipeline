#!/usr/bin/env bash
# Regenerate everything in results/gs_sensor_sim/ (needs a CUDA GPU, gsplat and the KITTI raw subset).
# Run from the repository root inside the environment described in the README ("3DGS sensor simulation").
set -euo pipefail
R=results/gs_sensor_sim
mkdir -p "$R"
export PYTHONWARNINGS=ignore
python scripts/gs_select_segments.py | tee "$R/logs_select_segments.txt"
python scripts/gs_train.py | tee "$R/logs_train.txt"
python scripts/gs_train.py --tag nodepth --set train.depth_lambda=0 | tee "$R/logs_train_nodepth.txt"
python scripts/gs_render_eval.py --tag nodepth | tee "$R/logs_render_eval_nodepth.txt"
python scripts/gs_detect_gap.py --tag nodepth | tee "$R/logs_detect_gap_nodepth.txt"
# main model last, so its render timings are taken with no other training job on the GPU
python scripts/gs_render_eval.py | tee "$R/logs_render_eval.txt"
python scripts/gs_detect_gap.py | tee "$R/logs_detect_gap.txt"
python scripts/gs_report.py | tee "$R/logs_report.txt"
