#!/usr/bin/env bash
# Build the ROS 2 package and run its launch test twice:
#   1. synthetic bag (what CI runs, here with the pretrained model)
#   2. 10 KITTI test frames with the pretrained model; requires confident Car detections
# The node runs under $AVP_PYTHON (default: the current python) so it can use the
# same onnxruntime install as the offline pipeline.
set -eo pipefail
cd "$(dirname "$0")/.."
REPO=$(pwd)
export AVP_PYTHON=${AVP_PYTHON:-$(command -v python)}
WORK=${AVP_WORK_DIR:-$(python -c "import yaml,os;print(os.path.expanduser(yaml.safe_load(open('configs/pipeline.yaml'))['work_dir']))")}
ONNX="$WORK/pointpillars.onnx"
set +u
source /opt/ros/jazzy/setup.bash
cd ros2_ws
colcon build --event-handlers console_cohesion+ 2>&1 | tail -3
source install/setup.bash
BAGS="$WORK/bags"; rm -rf "$BAGS"; mkdir -p "$BAGS"
"$AVP_PYTHON" -m av_perception_ros.make_bag --synthetic --frames 5 --out "$BAGS/synthetic"
"$AVP_PYTHON" -m av_perception_ros.make_bag --drive 2011_09_26_drive_0009_sync --start 0 --frames 10 --step 2 --out "$BAGS/kitti_0009"
echo "== launch test: synthetic bag =="
AVP_TEST_ONNX="$ONNX" AVP_TEST_BAG="$BAGS/synthetic" AVP_TEST_BAG_FRAMES=5 \
  colcon test --packages-select av_perception_ros --event-handlers console_direct+ --return-code-on-test-failure 2>&1 | grep -E "passed|failed|error|frame [0-9]+:" | tail -12
echo "== launch test: KITTI bag (10 test frames, pretrained model) =="
AVP_TEST_ONNX="$ONNX" AVP_TEST_BAG="$BAGS/kitti_0009" AVP_TEST_BAG_FRAMES=10 AVP_EXPECT_CARS=1 AVP_SAVE_DIR="$REPO/results/ros" \
  colcon test --packages-select av_perception_ros --event-handlers console_direct+ --return-code-on-test-failure 2>&1 | grep -E "passed|failed|error|frame [0-9]+:" | tail -14
colcon test-result --all | tail -2
cat "$REPO/results/ros/ros_launch_test_summary.json"
