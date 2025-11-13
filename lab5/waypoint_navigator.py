#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action._navigate_to_pose import NavigateToPose_FeedbackMessage
import time

class WaypointNavigator(Node):
    def __init__(self):
        super().__init__('waypoint_navigator')
        
        self.goal_publisher = self.create_publisher(PoseStamped, '/goal_pose', 10)
        self.feedback_subscriber = self.create_subscription(
            NavigateToPose_FeedbackMessage,
            '/navigate_to_pose/_action/feedback',
            self.feedback_callback,
            1
        )
        # Simulation waypoints
        self.waypoints = [
            [4.3, 1.86, 0.0],
            [0.8, 0.85, 0.0],
            [2.0, -0.1, 0.0]
        ]
        # Demo waypoints
        # self.waypoints = [
        #     [0.41, -0.15, 0.0],
        #     [0.36, 0.96, 0.0],
        #     [2.34, -0.039, 0.0]
        # ]
        # Test waypoints
        # self.waypoints = [
        #     [0.04, -0.03, 0.0],
        #     [1.21, 0.64, 0.0],
        #     [1.2, -0.3, 0.0]
        # ]
        self.current_waypoint_index = 0
        self.state = "IDLE"
        self.arrival_threshold = 0.3
        self.arrival_count = 0
        self.remaining_distance = None
        self.timer = self.create_timer(0.02, self.timer_callback)
            
    def publish_current_waypoint(self):
        if self.current_waypoint_index >= len(self.waypoints):
            print("All waypoints completed.")
            self.state = "COMPLETED"
            return
            
        waypoint = self.waypoints[self.current_waypoint_index]
        
        goal_pose = PoseStamped()
        goal_pose.header.frame_id = "map"
        goal_pose.header.stamp = self.get_clock().now().to_msg()
        goal_pose.pose.position.x = waypoint[0]
        goal_pose.pose.position.y = waypoint[1]
        goal_pose.pose.position.z = waypoint[2]
        goal_pose.pose.orientation.x = 0.0
        goal_pose.pose.orientation.y = 0.0
        goal_pose.pose.orientation.z = 0.0
        goal_pose.pose.orientation.w = 1.0
        print(f"Publishing waypoint {self.current_waypoint_index}")
        self.goal_publisher.publish(goal_pose)
        
        
    def feedback_callback(self, msg):
        distance_remaining = msg.feedback.distance_remaining
        self.remaining_distance = distance_remaining

    def timer_callback(self):
        if self.state == "IDLE":
            self.publish_current_waypoint()
            distance = self.remaining_distance
            if distance is not None and distance >= self.arrival_threshold:
                print("IDLE-->NAVIGATING")
                self.state = "NAVIGATING"
        elif self.state == "NAVIGATING":
            distance = self.remaining_distance
            if distance is not None:
                if distance < self.arrival_threshold:
                    self.arrival_count += 1
                else:
                    self.arrival_count = 0
                if self.arrival_count >= 50:
                    self.arrival_count = 0
                    print("Arrived at waypoint, halting...")
                    # Heading to next waypoint
                    self.current_waypoint_index += 1
                    self.publish_current_waypoint()
                    self.state = "HALT"
        elif self.state == "HALT":
            # Halt, keep publishing the waypoint until the command is acknowledged
            self.publish_current_waypoint()
            distance = self.remaining_distance
            if distance is not None and distance >= self.arrival_threshold:
                print("HALT-->NAVIGATING")
                self.state = "NAVIGATING"
            


def main(args=None):
    rclpy.init(args=args)
    waypoint_navigator = WaypointNavigator()
    try:
        rclpy.spin(waypoint_navigator)
    except KeyboardInterrupt:
        pass
    finally:
        waypoint_navigator.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()