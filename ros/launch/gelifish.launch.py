"""GeLiFiSH node, optionally with RViz.

    ros2 launch gelifish_ros gelifish.launch.py [params_file:=...] [cloud_topic:=...] [world_frame:=...]
                                                [rviz:=true] [use_sim_time:=true]

cloud_topic / world_frame override the params file when given.  use_sim_time for bags played with --clock.  RViz's
fixed frame is set to the world frame (a copy of rviz/gelifish.rviz with it substituted).
"""
import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _setup(context):
    share = get_package_share_directory("gelifish_ros")
    params_file = LaunchConfiguration("params_file").perform(context)
    cloud_topic = LaunchConfiguration("cloud_topic").perform(context)
    world_frame = LaunchConfiguration("world_frame").perform(context)
    sim_time = LaunchConfiguration("use_sim_time").perform(context).lower() == "true"
    over = {"use_sim_time": sim_time}
    if cloud_topic:
        over["cloud_topic"] = cloud_topic
    if world_frame:
        over["world_frame"] = world_frame
    else:
        world_frame = yaml.safe_load(open(params_file))["gelifish"]["ros__parameters"].get("world_frame", "odom")
    actions = [Node(package="gelifish_ros", executable="gelifish_node", name="gelifish", output="screen",
                    parameters=[params_file, over])]
    if LaunchConfiguration("rviz").perform(context).lower() == "true":
        text = open(os.path.join(share, "rviz", "gelifish.rviz")).read().replace("Fixed Frame: odom",
                                                                                 f"Fixed Frame: {world_frame}")
        rviz_file = os.path.join(tempfile.gettempdir(), "gelifish.rviz")
        with open(rviz_file, "w") as f:
            f.write(text)
        actions.append(Node(package="rviz2", executable="rviz2", name="gelifish_rviz", arguments=["-d", rviz_file],
                            parameters=[{"use_sim_time": sim_time}], output="log"))
    return actions


def generate_launch_description():
    share = get_package_share_directory("gelifish_ros")
    return LaunchDescription([
        DeclareLaunchArgument("params_file", default_value=os.path.join(share, "config", "gelifish.yaml")),
        DeclareLaunchArgument("cloud_topic", default_value="", description="overrides the params file"),
        DeclareLaunchArgument("world_frame", default_value="", description="overrides the params file"),
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        OpaqueFunction(function=_setup),
    ])
