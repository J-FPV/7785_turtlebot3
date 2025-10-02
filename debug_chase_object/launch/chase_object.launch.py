#!/usr/bin/env python3

# Authors: Shaoyu Zeng, Shanyu Jiang

import os
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare

def generate_launch_description():
    # Include camera and robot bringup launch
    camera_robot_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('turtlebot3_bringup'),
                'launch',
                'camera_robot.launch.py'
            ])
        ])
    )

    # Object detection node
    detect_object_node = Node(
        package='debug_chase_object',
        executable='detect_object',
        name='detect_object_node',
        output='screen'
    )

    # Object range estimation node
    get_object_range_node = Node(
        package='debug_chase_object',
        executable='get_object_range',
        name='get_object_range_node',
        output='screen'
    )

    # Object chasing control node
    chase_object_node = Node(
        package='debug_chase_object',
        executable='chase_object',
        name='chase_object_node',
        output='screen'
    )

    return LaunchDescription([
        camera_robot_launch,
        detect_object_node,
        get_object_range_node,
        chase_object_node,
    ])