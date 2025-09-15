#!/usr/bin/env python3

# Authors: Shaoyu Zeng, Shanyu Jiang

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PointStamped, Twist
import math

class RotateRobotNode(Node):
    def __init__(self):
        super().__init__('rotate_robot_node')
        
        # Subscriber for ball position
        self.ball_subscription = self.create_subscription(
            PointStamped,
            '/detected_ball_position',
            self.ball_callback,
            10
        )
        
        # Publisher for robot velocity commands
        self._vel_publish = self.create_publisher(Twist, '/cmd_vel', 5)
        
        # Robot control parameters
        self.IMAGE_CENTER_X = 160       # Camera center
        self.CENTER_TOLERANCE = 20      # Pixel tolerance for "centered"
        self.MAX_ANGULAR_VEL = 0.8      # Maximum angular velocity (rad/s)
        self.MIN_ANGULAR_VEL = 0.3      # Minimum angular velocity (rad/s)
        
        # Timer to stop robot if no ball detected for a while
        self.last_ball_time = self.get_clock().now()
        self.timeout_duration = 2.0  # seconds
        
        # Timer to check for timeout
        self.timer = self.create_timer(0.1, self.check_timeout)
        
        self.get_logger().info('Rotate Robot Node initialized')
        self.get_logger().info(f'Listening for ball positions on /detected_ball_position')

    def ball_callback(self, msg):
        """Callback for received ball position"""
        # Update last ball detection time
        self.last_ball_time = self.get_clock().now()
        
        # Extract ball position (x, y stored in point.x, point.y)
        ball_x = msg.point.x
        ball_y = msg.point.y
        ball_radius = msg.point.z
        
        # Control robot rotation based on ball x position
        self.control_robot_rotation(ball_x, ball_y, ball_radius)

    def control_robot_rotation(self, ball_x, ball_y, ball_radius):
        """Control robot rotation to center the ball in camera view"""
        twist_msg = Twist()
        
        # Calculate error from image center
        error_x = ball_x - self.IMAGE_CENTER_X
        
        # Check if ball is centered (within tolerance)
        if abs(error_x) <= self.CENTER_TOLERANCE:
            # Ball is centered, stop rotation
            twist_msg.angular.z = 0.0
            self.get_logger().info(f'Ball is centered at x={ball_x:.0f}! Stopping rotation.')
        else:
            # Calculate angular velocity based on error
            # Normalize error to [-1, 1] range
            normalized_error = error_x / self.IMAGE_CENTER_X
            
            # Scale to angular velocity
            angular_vel = normalized_error * self.MAX_ANGULAR_VEL
            
            # Apply minimum velocity threshold
            if abs(angular_vel) < self.MIN_ANGULAR_VEL:
                angular_vel = self.MIN_ANGULAR_VEL if angular_vel > 0 else -self.MIN_ANGULAR_VEL
            
            # Clamp to maximum velocity
            angular_vel = max(-self.MAX_ANGULAR_VEL, min(self.MAX_ANGULAR_VEL, angular_vel))
            
            # Negative because: positive error (ball on right) = turn left (negative angular.z)
            twist_msg.angular.z = -angular_vel
            
            direction = "left" if angular_vel > 0 else "right"
            self.get_logger().info(f'Ball at x={ball_x:.0f}, error={error_x:.0f}, turning {direction} at {abs(angular_vel):.2f} rad/s')
        
        # Publish velocity command
        self._vel_publish.publish(twist_msg)

    def check_timeout(self):
        """Check if we should stop robot due to no ball detection"""
        current_time = self.get_clock().now()
        time_diff = (current_time - self.last_ball_time).nanoseconds / 1e9  # Convert to seconds
        
        if time_diff > self.timeout_duration:
            # No ball detected for timeout duration, stop robot
            twist_msg = Twist()
            twist_msg.angular.z = 0.0
            self._vel_publish.publish(twist_msg)
            
            # Only log once every few seconds to avoid spam
            if int(time_diff) % 3 == 0:
                self.get_logger().info(f'No ball detected for {time_diff:.1f}s, robot stopped.')

def main(args=None):
    rclpy.init(args=args)
    
    rotate_robot_node = RotateRobotNode()
    
    try:
        rclpy.spin(rotate_robot_node)
    except KeyboardInterrupt:
        pass
    finally:
        # Stop robot on shutdown
        twist_msg = Twist()
        twist_msg.angular.z = 0.0
        rotate_robot_node._vel_publish.publish(twist_msg)
        rotate_robot_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()