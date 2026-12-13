# ROS 2 Jazzy + CPU inference (ONNX Runtime). No CUDA, no PyTorch: runs on any x86_64 host.
#   docker build -f docker/Dockerfile -t av-perception-ros .
#   docker run --rm -v /path/to/models:/models av-perception-ros \
#       ros2 launch av_perception_ros perception.launch.py model_path:=/models/pointpillars.onnx bag:=/models/kitti_bag
FROM ros:jazzy-ros-base

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-pip python3-numpy python3-scipy python3-pil python3-yaml \
        cmake g++ \
        ros-jazzy-vision-msgs ros-jazzy-rosbag2-storage-mcap ros-jazzy-tf2-ros-py \
        ros-jazzy-message-filters ros-jazzy-launch-testing-ros \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --break-system-packages --no-cache-dir onnxruntime==1.22.0 pybind11==2.13.6 scikit-build-core==0.10.7

# perception library (numpy + C++ kernels); torch is not needed at run time
WORKDIR /opt/avp
COPY pyproject.toml CMakeLists.txt README.md LICENSE ./
COPY cpp cpp
COPY avp avp
RUN pip3 install --break-system-packages --no-cache-dir --no-build-isolation --no-deps . \
    && rm -rf build

# ROS 2 package
COPY ros2_ws/src /opt/ros2_ws/src
RUN . /opt/ros/jazzy/setup.sh && cd /opt/ros2_ws && colcon build && rm -rf build log

COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["ros2", "launch", "av_perception_ros", "perception.launch.py", "model_path:=/models/pointpillars.onnx"]
