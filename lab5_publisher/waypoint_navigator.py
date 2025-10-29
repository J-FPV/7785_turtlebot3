#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action._navigate_to_pose import NavigateToPose_FeedbackMessage
import time

class WaypointNavigator(Node):
    def __init__(self):
        super().__init__('waypoint_navigator')
        
        # Publisher for goal poses
        self.goal_publisher = self.create_publisher(
            PoseStamped, 
            '/goal_pose', 
            10
        )
        
        # Subscriber for navigation feedback
        self.feedback_subscriber = self.create_subscription(
            NavigateToPose_FeedbackMessage,
            '/navigate_to_pose/_action/feedback',
            self.feedback_callback,
            10
        )
        
        # Hardcoded waypoints [x, y, z, orientation_w]
        self.waypoints = [
            [2.0, 0.5, 0.0, 1.0],    # Waypoint 1
            [3.9, -0.85, 0.0, 1.0],  # Waypoint 2  
            [0.0, 0.0, 0.0, 1.0]     # Waypoint 3 (back to origin)
        ]
        
        # State variables
        self.current_waypoint_index = 0
        self.state = "IDLE"  # States: IDLE, WAITING_FOR_DISTANCE_CHANGE, NAVIGATING, COMPLETED
        self.last_distance = None
        self.distance_change_threshold = 0.5  # Minimum distance change to confirm new goal
        self.arrival_threshold = 0.3  # Distance threshold to consider waypoint reached
        self.goal_published_time = None
        self.distance_change_confirmed = False
        
        # Timer to start navigation after initialization
        self.create_timer(2.0, self.start_navigation)
        
        self.get_logger().info('Waypoint Navigator initialized')
        self.get_logger().info(f'Total waypoints: {len(self.waypoints)}')
        for i, wp in enumerate(self.waypoints):
            self.get_logger().info(f'  Waypoint {i+1}: x={wp[0]}, y={wp[1]}')
        
    def start_navigation(self):
        """Start navigation by publishing the first waypoint"""
        if self.state == "IDLE" and self.current_waypoint_index < len(self.waypoints):
            self.publish_current_waypoint()
            
    def publish_current_waypoint(self):
        """Publish the current waypoint as a goal pose"""
        if self.current_waypoint_index >= len(self.waypoints):
            self.get_logger().info('🎉 All waypoints completed!')
            self.state = "COMPLETED"
            return
            
        waypoint = self.waypoints[self.current_waypoint_index]
        
        # Create PoseStamped message
        goal_pose = PoseStamped()
        goal_pose.header.frame_id = "map"
        goal_pose.header.stamp = self.get_clock().now().to_msg()
        
        goal_pose.pose.position.x = waypoint[0]
        goal_pose.pose.position.y = waypoint[1]
        goal_pose.pose.position.z = waypoint[2]
        
        goal_pose.pose.orientation.x = 0.0
        goal_pose.pose.orientation.y = 0.0
        goal_pose.pose.orientation.z = 0.0
        goal_pose.pose.orientation.w = waypoint[3]
        
        # Publish the goal
        self.goal_publisher.publish(goal_pose)
        
        self.get_logger().info(
            f'📍 Published waypoint {self.current_waypoint_index + 1}/{len(self.waypoints)}: '
            f'x={waypoint[0]}, y={waypoint[1]}'
        )
        
        # Update state
        self.state = "WAITING_FOR_DISTANCE_CHANGE"
        self.goal_published_time = time.time()
        self.distance_change_confirmed = False
        self.last_distance = None
        
    def feedback_callback(self, msg):
        """Process navigation feedback messages"""
        try:
            # Extract distance remaining from feedback
            distance_remaining = msg.feedback.distance_remaining
            current_time = time.time()
            
            if self.state == "WAITING_FOR_DISTANCE_CHANGE":
                # Wait for distance to change significantly to confirm robot started moving to new goal
                if self.last_distance is not None:
                    distance_change = abs(distance_remaining - self.last_distance)
                    
                    # Check if enough time has passed and distance changed significantly
                    if (current_time - self.goal_published_time > 2.0 and 
                        distance_change > self.distance_change_threshold):
                        
                        self.distance_change_confirmed = True
                        self.state = "NAVIGATING"
                        self.get_logger().info(
                            f'✅ Distance change confirmed ({distance_change:.2f}m), '
                            f'now navigating to waypoint {self.current_waypoint_index + 1}'
                        )
                        
                # Also check if we're already close (might be a nearby waypoint)
                elif (current_time - self.goal_published_time > 1.0 and 
                      distance_remaining <= self.arrival_threshold):
                    self.get_logger().info(
                        f'🎯 Already close to waypoint {self.current_waypoint_index + 1}, '
                        f'distance: {distance_remaining:.2f}m'
                    )
                    self.state = "NAVIGATING"
                        
            elif self.state == "NAVIGATING":
                # Check if robot has arrived at the waypoint
                if distance_remaining <= self.arrival_threshold:
                    self.get_logger().info(
                        f'🎯 Reached waypoint {self.current_waypoint_index + 1}! '
                        f'Distance remaining: {distance_remaining:.2f}m'
                    )
                    
                    # Move to next waypoint
                    self.current_waypoint_index += 1
                    
                    if self.current_waypoint_index < len(self.waypoints):
                        # Wait a bit before publishing next waypoint
                        self.get_logger().info(f'⏱️  Waiting 3 seconds before next waypoint...')
                        self.create_timer(3.0, self.publish_next_waypoint_delayed)
                        self.state = "IDLE"
                    else:
                        self.get_logger().info('🏁 All waypoints navigation completed successfully!')
                        self.state = "COMPLETED"
                        
                else:
                    # Log progress occasionally (every 10 seconds)
                    if hasattr(self, '_last_log_time'):
                        if current_time - self._last_log_time > 10.0:
                            self.get_logger().info(
                                f'🚀 Navigating to waypoint {self.current_waypoint_index + 1}, '
                                f'distance remaining: {distance_remaining:.2f}m'
                            )
                            self._last_log_time = current_time
                    else:
                        self._last_log_time = current_time
            
            # Update last distance for next iteration
            self.last_distance = distance_remaining
            
        except Exception as e:
            self.get_logger().error(f'❌ Error processing feedback: {str(e)}')
            
    def publish_next_waypoint_delayed(self):
        """Publish next waypoint after a delay (called by timer)"""
        if self.current_waypoint_index < len(self.waypoints):
            self.publish_current_waypoint()


def main(args=None):
    rclpy.init(args=args)
    
    waypoint_navigator = WaypointNavigator()
    
    try:
        rclpy.spin(waypoint_navigator)
    except KeyboardInterrupt:
        waypoint_navigator.get_logger().info('🛑 Navigation interrupted by user')
    finally:
        waypoint_navigator.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()