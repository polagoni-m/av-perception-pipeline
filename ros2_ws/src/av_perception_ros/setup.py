from glob import glob

from setuptools import find_packages, setup

package_name = "av_perception_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="polagoni-m",
    maintainer_email="polagoni-m@users.noreply.github.com",
    description="ROS 2 node for the av-perception-pipeline",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "perception_node = av_perception_ros.perception_node:main",
            "make_bag = av_perception_ros.make_bag:main",
        ],
    },
)
