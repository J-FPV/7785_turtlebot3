#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist, Point
import math
import numpy as np

class GoToGoalNode(Node):
    def __init__(self):
        super().__init__('go_to_goal_node')
        
        self.odom_subscription = self.create_subscription(
            Odometry,
            '/odom',
            self.odom_callback,
            1
        )
        
        self.cmd_vel_publisher = self.create_publisher(
            Twist,
            '/cmd_vel',
            10
        )
        
        self.waypoints = [
            [0.5, 0.0],
            [0.5, 0.4],
            [0.0, 0.4]
        ]
        
        self.current_waypoint_index = 0
        self.current_position = [0.0, 0.0]
        self.current_yaw = 0.0
        self.threshold = 0.03
        self.task_completed = False

        # Relative odometry variables
        self.Init = True
        self.Init_ang = 0.0
        self.Init_pos = Point()
        self.globalPos = Point()
        self.globalAng = 0.0

        self.kp_linear = 1.0
        self.kp_angular = 3.0
        
        self.timer = self.create_timer(0.2, self.control_loop)
        
        self.get_logger().info('Go to Goal Node initialized')

    def odom_callback(self, msg):
        self.update_Odometry(msg)
        self.current_position[0] = self.globalPos.x
        self.current_position[1] = self.globalPos.y
        self.current_yaw = self.globalAng

    def update_Odometry(self, Odom):
        position = Odom.pose.pose.position
        q = Odom.pose.pose.orientation
        orientation = np.arctan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        
        if self.Init:
            self.Init = False
            self.Init_ang = orientation
            self.globalAng = self.Init_ang
            Mrot = np.matrix([[np.cos(self.Init_ang), np.sin(self.Init_ang)],
                             [-np.sin(self.Init_ang), np.cos(self.Init_ang)]])
            self.Init_pos.x = Mrot.item((0,0))*position.x + Mrot.item((0,1))*position.y
            self.Init_pos.y = Mrot.item((1,0))*position.x + Mrot.item((1,1))*position.y
            self.Init_pos.z = position.z
        
        Mrot = np.matrix([[np.cos(self.Init_ang), np.sin(self.Init_ang)],
                         [-np.sin(self.Init_ang), np.cos(self.Init_ang)]])
        self.globalPos.x = Mrot.item((0,0))*position.x + Mrot.item((0,1))*position.y - self.Init_pos.x
        self.globalPos.y = Mrot.item((1,0))*position.x + Mrot.item((1,1))*position.y - self.Init_pos.y
        self.globalAng = orientation - self.Init_ang

    def get_waypoint(self):
        if self.current_waypoint_index >= len(self.waypoints):
            self.task_completed = True
            return
        
        goal = self.waypoints[self.current_waypoint_index]
        dx = goal[0] - self.current_position[0]
        dy = goal[1] - self.current_position[1]
        distance = math.sqrt(dx*dx + dy*dy)
        if distance < self.threshold:
            self.current_waypoint_index += 1
            self.get_logger().info(f'Waypoint {self.current_waypoint_index} reached')
            if self.current_waypoint_index >= len(self.waypoints):
                self.task_completed = True
                self.get_logger().info('All waypoints reached')

    def get_state(self):
        # TODO: subscribe to the obstacle information and use state machine to switch between
        # GoToGoal, AvoidObstacle, FWCW, FWCCW
        return "GoToGoal"

    def get_goal_vector(self):
        if self.current_waypoint_index >= len(self.waypoints):
            return None
        
        goal = self.waypoints[self.current_waypoint_index]
        dx = goal[0] - self.current_position[0]
        dy = goal[1] - self.current_position[1]
        distance = math.sqrt(dx*dx + dy*dy)
        goal_angle = math.atan2(dy, dx)
        # print(f'Goal: {goal}, DX: {dx}, DY: {dy}, Distance: {distance}, Goal Angle: {goal_angle}')
        return [dx, dy, distance, goal_angle]

    def move(self, goal_vector):
        twist = Twist()
        if self.task_completed:
            self.cmd_vel_publisher.publish(twist)
            return
        if goal_vector is None:
            self.cmd_vel_publisher.publish(twist)
            return
        
        dx, dy, distance, goal_angle = goal_vector
        
        angle_error = goal_angle - self.current_yaw
        while angle_error > math.pi:
            angle_error -= 2 * math.pi
        while angle_error < -math.pi:
            angle_error += 2 * math.pi
        
        twist.linear.x = self.kp_linear * distance
        twist.angular.z = self.kp_angular * angle_error
        
        if abs(angle_error) > 0.2:
            twist.linear.x = 0.0
        
        twist.linear.x = max(-0.1, min(0.1, twist.linear.x))
        twist.angular.z = max(-0.3, min(0.3, twist.angular.z))
        
        self.cmd_vel_publisher.publish(twist)

    def control_loop(self):
        # self.get_logger().info(f'Position: {self.current_position}, Yaw: {self.current_yaw}')

        self.get_waypoint()
        current_state = self.get_state()
        goal_vector = self.get_goal_vector()
        self.move(goal_vector)

def main(args=None):
    rclpy.init(args=args)
    go_to_goal_node = GoToGoalNode()
    rclpy.spin(go_to_goal_node)
    go_to_goal_node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

