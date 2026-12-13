"""Launch the perception node, optionally playing a bag into it.

    ros2 launch av_perception_ros perception.launch.py model_path:=/path/pointpillars.onnx bag:=/tmp/kitti_bag

If AVP_PYTHON is set, the node runs under that interpreter (e.g. a venv that has
onnxruntime-gpu); otherwise the system python3 is used.
"""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    model = LaunchConfiguration("model_path")
    bag = LaunchConfiguration("bag")
    py = os.environ.get("AVP_PYTHON")
    node = Node(
        package="av_perception_ros",
        executable="perception_node",
        name="av_perception",
        output="screen",
        prefix=py if py else None,
        parameters=[
            {
                "model_path": model,
                "device": LaunchConfiguration("device"),
                "score_threshold": LaunchConfiguration("score_threshold"),
            }
        ],
    )
    play = ExecuteProcess(
        cmd=["ros2", "bag", "play", bag, "--rate", LaunchConfiguration("rate"), "--wait-for-all-acked", "60000", "--delay", "2"],
        output="screen",
        condition=IfCondition(PythonExpression(["'", bag, "' != ''"])),
    )
    return LaunchDescription(
        [
            DeclareLaunchArgument("model_path", description="ONNX model exported by scripts/export_onnx.py"),
            DeclareLaunchArgument("bag", default_value="", description="rosbag2 to play (optional)"),
            DeclareLaunchArgument("device", default_value="cpu", description="cpu or cuda (ONNX Runtime provider)"),
            DeclareLaunchArgument("score_threshold", default_value="0.3"),
            DeclareLaunchArgument("rate", default_value="1.0"),
            DeclareLaunchArgument("play_delay", default_value="4.0", description="seconds to wait for the model to load"),
            node,
            TimerAction(period=LaunchConfiguration("play_delay"), actions=[play]),
        ]
    )
