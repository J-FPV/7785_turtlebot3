#!/bin/bash

# ROS2 Goal Pose Publisher Script
# Usage: ./pub.sh [x] [y] [frame_id]
# Defaults: x=3.9, y=-0.85, frame_id="map"

# Default values
X_POS=${1:-2}
Y_POS=${2:-0.5}
FRAME_ID=${3:-"map"}

echo "Publishing goal pose to /goal_pose:"
echo "  Position: x=$X_POS, y=$Y_POS, z=0.0"
echo "  Frame ID: $FRAME_ID"
echo "  Orientation: x=0, y=0, z=0, w=1.0 (no rotation)"

ros2 topic pub /goal_pose geometry_msgs/msg/PoseStamped \
  "{
    header: {
      stamp: {sec: 0, nanosec: 0},
      frame_id: \"$FRAME_ID\"
    },
    pose: {
      position: {x: $X_POS, y: $Y_POS, z: 0.0},
      orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}
    }
  }"