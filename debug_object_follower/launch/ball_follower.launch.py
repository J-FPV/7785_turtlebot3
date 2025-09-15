#!/usr/bin/env python3

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare
import os

def generate_launch_description():
    
    # Include the camera_robot launch file
    # camera_robot_launch = IncludeLaunchDescription(
    #     PythonLaunchDescriptionSource([
    #         PathJoinSubstitution([
    #             FindPackageShare('turtlebot3_bringup'),
    #             'launch',
    #             'camera_robot.launch.py'
    #         ])
    #     ])
    # )
    
    # Ball finder node
    ball_finder_node = Node(
        package='debug_object_follower',
        executable='ball_finder_node',
        name='ball_finder_node',
        output='screen',
        parameters=[
            {'use_sim_time': False}
        ]
    )
    
    # Robot rotate node
    rotate_robot_node = Node(
        package='debug_object_follower',
        executable='rotate_robot_node',
        name='rotate_robot_node',
        output='screen',
        parameters=[
            {'use_sim_time': False}
        ]
    )
    
    return LaunchDescription([
        # camera_robot_launch,
        ball_finder_node,
        rotate_robot_node,
    ])