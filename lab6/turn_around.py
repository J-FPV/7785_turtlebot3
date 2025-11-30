#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from tf2_ros import TransformListener, Buffer
import math

class TurnAroundNode(Node):
    def __init__(self):
        super().__init__('turn_around_node')
        
        # Publisher: direct velocity commands like maze_runner_op.py
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        self.target_angle = 0.0
        self.turning_complete = False
        
        # Timer at 5 Hz like maze_runner_op.py
        self.timer = self.create_timer(0.2, self.state_machine)
        self.initialize_flag = True
        
        self.get_logger().info("Turn Around Node started - will turn 180 degrees")

    def get_current_pose(self):
        try:
            transform = self.tf_buffer.lookup_transform(
                'odom',
                'base_footprint',
                time=rclpy.time.Time(),
            )
            return transform
        except Exception as e:
            self.get_logger().warn(f"TF lookup failed: {e}")
            return None
    
    def get_current_yaw(self, transform):
        q = transform.transform.rotation
        return math.atan2(2.0*(q.w*q.z + q.x*q.y), 1.0-2.0*(q.y*q.y + q.z*q.z))
    
    def execute_turn(self, target_angle):
        if self.initialize_flag:
            return
        
        current_transform = self.get_current_pose()
        if not current_transform:
            return
        
        current_yaw = self.get_current_yaw(current_transform)
        
        # Normalize angle difference to [-pi, pi]
        angle_diff = target_angle - current_yaw
        while angle_diff > math.pi:
            angle_diff -= 2 * math.pi
        while angle_diff < -math.pi:
            angle_diff += 2 * math.pi
        
        # If close enough to target angle (within 1 degree), stop turning
        if abs(angle_diff) <= math.radians(1):
            self.turning_complete = True
            stop_twist = Twist()
            self.cmd_vel_pub.publish(stop_twist)
            self.get_logger().info(f"Turn complete! Final yaw: {math.degrees(current_yaw):.1f}°")
            return
        
        # Simple P-controller for angular velocity like maze_runner_op.py
        k_angular = 0.5
        angular_z = k_angular * angle_diff

        # Limit max angular speed
        max_ang_speed = 0.4  # rad/s
        angular_z = max(-max_ang_speed, min(max_ang_speed, angular_z))

        twist = Twist()
        twist.linear.x = 0.0
        twist.angular.z = angular_z
        self.cmd_vel_pub.publish(twist)

    def state_machine(self):
        if self.initialize_flag:
            current_transform = self.get_current_pose()
            if current_transform:
                self.initialize_flag = False
                current_yaw = self.get_current_yaw(current_transform)
                self.target_angle = current_yaw + math.pi  # Add 180 degrees
                self.get_logger().info(f"Turn Around initialized. Starting yaw: {math.degrees(current_yaw):.2f}°, Target: {math.degrees(self.target_angle):.2f}°")
            else:
                self.get_logger().info("Waiting for initial pose...")
                return

        if self.turning_complete:
            # Turn is complete, keep robot stopped
            twist = Twist()
            self.cmd_vel_pub.publish(twist)
            return

        # Execute the turn using direct velocity control
        self.execute_turn(self.target_angle)

def main(args=None):
    rclpy.init(args=args)
    node = TurnAroundNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Turn Around Node shutting down")
    
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()