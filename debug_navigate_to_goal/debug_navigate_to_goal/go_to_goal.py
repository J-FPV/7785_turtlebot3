#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
import math

class GoToGoalNode(Node):
    def __init__(self):
        super().__init__('go_to_goal_node')
        
        self.odom_subscription = self.create_subscription(
            Odometry,
            '/odom',
            self.odom_callback,
            10
        )
        
        self.cmd_vel_publisher = self.create_publisher(
            Twist,
            '/cmd_vel',
            10
        )
        
        self.waypoints = [
            [1.5, 0.0],
            [1.5, 1.4],
            [0.0, 1.4]
        ]
        
        self.current_waypoint_index = 0
        self.current_position = [0.0, 0.0]
        self.current_yaw = 0.0
        self.threshold = 0.03
        
        self.kp_linear = 0.5
        self.kp_angular = 1.0
        
        self.timer = self.create_timer(0.1, self.control_loop)
        
        self.get_logger().info('Go to Goal Node initialized')

    def odom_callback(self, msg):
        self.current_position[0] = msg.pose.pose.position.x
        self.current_position[1] = msg.pose.pose.position.y
        
        orientation_q = msg.pose.pose.orientation
        siny_cosp = 2 * (orientation_q.w * orientation_q.z + orientation_q.x * orientation_q.y)
        cosy_cosp = 1 - 2 * (orientation_q.y * orientation_q.y + orientation_q.z * orientation_q.z)
        self.current_yaw = math.atan2(siny_cosp, cosy_cosp)

    def control_loop(self):
        if self.current_waypoint_index >= len(self.waypoints):
            twist = Twist()
            self.cmd_vel_publisher.publish(twist)
            self.get_logger().info('All waypoints reached')
            return
        
        goal = self.waypoints[self.current_waypoint_index]
        
        dx = goal[0] - self.current_position[0]
        dy = goal[1] - self.current_position[1]
        
        distance = math.sqrt(dx*dx + dy*dy)
        
        if distance < self.threshold:
            self.current_waypoint_index += 1
            self.get_logger().info(f'Waypoint {self.current_waypoint_index} reached')
            return
        
        goal_angle = math.atan2(dy, dx)
        angle_error = goal_angle - self.current_yaw
        
        while angle_error > math.pi:
            angle_error -= 2 * math.pi
        while angle_error < -math.pi:
            angle_error += 2 * math.pi
        
        twist = Twist()
        twist.linear.x = self.kp_linear * distance
        twist.angular.z = self.kp_angular * angle_error
        
        if abs(angle_error) > 0.3:
            twist.linear.x = 0.0
        
        twist.linear.x = max(-0.3, min(0.3, twist.linear.x))
        twist.angular.z = max(-1.0, min(1.0, twist.angular.z))
        
        self.cmd_vel_publisher.publish(twist)

def main(args=None):
    rclpy.init(args=args)
    go_to_goal_node = GoToGoalNode()
    rclpy.spin(go_to_goal_node)
    go_to_goal_node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

