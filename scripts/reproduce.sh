#!/usr/bin/env bash
# Regenerate every number and figure in results/ from scratch.
#
#   bash scripts/reproduce.sh            # full run (needs the CUDA GPU, data and weights)
#   SKIP_DOWNLOAD=1 bash scripts/reproduce.sh
#   WITH_DOCKER=1 bash scripts/reproduce.sh   # also rebuild the Docker image (results/docker_image.txt)
#   AVP_WORK_DIR=/some/dir bash scripts/reproduce.sh   # caches, ONNX and engines go there
#
# Steps: data (checksummed) -> weights -> LiDAR + camera inference (caches cleared)
#        -> fusion tuning on 'tune' -> AP on 'test' -> ONNX export -> TensorRT engines
#        -> latency + accuracy drift -> figures/GIF -> ROS bag + launch test log.
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=configs/pipeline.yaml
WORK=${AVP_WORK_DIR:-$(python -c "import yaml,os;print(os.path.expanduser(yaml.safe_load(open('$CFG'))['work_dir']))")}

if [ -z "${SKIP_DOWNLOAD:-}" ]; then
  python scripts/prepare_data.py
  python scripts/download_weights.py
fi
python scripts/prepare_data.py --verify

rm -rf "$WORK/cache"   # results/experiments.csv is an append-only log and is kept
mkdir -p results
python scripts/tune_fusion.py      | tee results/logs_tune_fusion.txt
python scripts/evaluate.py         | tee results/logs_evaluate.txt
# the same comparison on the tune split (no test data): fusion v2 and the earlier v1 design
python scripts/evaluate.py --split tune | tee results/logs_evaluate_tune.txt
python scripts/evaluate.py --split tune --tag tune_fusion_v1 \
  --set fusion.params_file=results/history/fusion_params_v1.yaml fusion.merge_riders=false | tee -a results/logs_evaluate_tune.txt
python scripts/export_onnx.py      | tee results/logs_export_onnx.txt
python scripts/build_trt.py        | tee results/logs_build_trt.txt
python scripts/benchmark.py        | tee results/logs_benchmark.txt
python scripts/make_figures.py     | tee results/logs_figures.txt
python -m pytest -q -rs            | tee results/logs_pytest.txt
bash scripts/ros_demo.sh           | tee results/logs_ros_launch_test.txt
if [ -n "${WITH_DOCKER:-}" ]; then
  bash scripts/docker_smoke.sh     # rebuilds the image and rewrites results/docker_image.txt
fi
echo "done: see results/"
