#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from std_msgs.msg import String, Float32
from nav2_msgs.action._navigate_to_pose import NavigateToPose_FeedbackMessage
from tf2_ros import TransformListener, Buffer
import tf2_geometry_msgs
import math
import json
from rclpy.qos import QoSProfile, QoSHistoryPolicy, QoSReliabilityPolicy, QoSDurabilityPolicy
from collections import Counter

sign_name = ["Wall", "Left", "Right", "TurnAround", "Stop", "Goal"]


class MazeRunner(Node):
    def __init__(self):
        super().__init__('maze_runner')
        
        self.goal_publisher = self.create_publisher(PoseStamped, '/goal_pose', 10)
        self.target_pose_publisher = self.create_publisher(PoseStamped, '/target_pose', 10)
        self.target_yaw_publisher = self.create_publisher(Float32, '/target_yaw', 10)
        self.sign_subscriber = self.create_subscription(
            String, '/sign_classification', self.sign_callback, 10)
        self.feedback_subscriber = self.create_subscription(
            NavigateToPose_FeedbackMessage, '/navigate_to_pose/_action/feedback',
            self.feedback_callback, 1)
        self.cmd_vel_subscriber = self.create_subscription(
            Twist, '/cmd_vel', lambda msg: setattr(self, 'cmd_vel', msg), 1)
        self.forward_distance_subscriber = self.create_subscription(
            Float32, '/forward_distance', self.forward_distance_callback, 10)
        self.turning_publisher = self.create_publisher(Twist, '/cmd_vel', 10)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        self.state = "start"
        self.init_pose = None
        self.current_pose = None
        self.current_yaw = None
        self.target_pose = None
        self.target_yaw = None
        
        self.sign_results = []
        self.confirmed_sign = None
        self.confirmed_length = 20
        self.distance_remaining = None
        self.turning_complete = False
        self.cmd_vel = Twist()
        self.forward_distance = None
        self.step_length = 0.45
        self.goal_sent = False
        
        # Stop and see state variables
        self.stop_and_see_count = 0
        self.stop_and_see_duration = 30
        
        # Timeout mechanism to prevent getting stuck
        self.state_timeout_count = 0
        self.state_timeout_limit = 300
        self.last_state = None
        
        self.timer = self.create_timer(0.1, self.control_loop)
        self.init_flag = False

    def get_current_pose(self):
        try:
            transform = self.tf_buffer.lookup_transform(
                'map',
                'base_footprint',
                time=rclpy.time.Time(),
            )

            pose = PoseStamped()
            pose.header.frame_id = 'map'
            pose.header.stamp = self.get_clock().now().to_msg()

            pose.pose.position.x = transform.transform.translation.x
            pose.pose.position.y = transform.transform.translation.y
            pose.pose.position.z = transform.transform.translation.z
            pose.pose.orientation = transform.transform.rotation

            return pose
        except Exception as e:
            self.get_logger().warn(f"TF lookup failed: {e}")
            return None

    def get_yaw_from_pose(self, pose):
        q = pose.pose.orientation
        return math.atan2(2.0*(q.w*q.z + q.x*q.y), 1.0-2.0*(q.y*q.y + q.z*q.z))
    
    def move_forward(self, pose, length):
        # Use target_yaw for direction to ensure consistency
        yaw = self.target_yaw if self.target_yaw is not None else self.get_yaw_from_pose(pose)
        new_x = pose.pose.position.x + length * math.cos(yaw)
        new_y = pose.pose.position.y + length * math.sin(yaw)
        new_pose = PoseStamped()
        new_pose.header = pose.header
        new_pose.pose.position.x = new_x
        new_pose.pose.position.y = new_y
        new_pose.pose.position.z = pose.pose.position.z
        # Keep the current orientation (don't change target_yaw)
        new_pose.pose.orientation = pose.pose.orientation
        
        return new_pose

    def update_sign_result(self):
        if len(self.sign_results) < self.confirmed_length:
            return None
        recent_results = self.sign_results[-self.confirmed_length:]
        counter = Counter(recent_results)
        mode, count = counter.most_common(1)[0]
        freq = count / len(recent_results)
        if freq > 0.8:
            self.confirmed_sign = mode
        else:
            self.confirmed_sign = 0
    
    def sign_callback(self, msg):
        try:
            data = json.loads(msg.data)
            if data["confidence"]>0.8:
                self.sign_results.append(data["class_id"])
            if len(self.sign_results) > self.confirmed_length:
                self.sign_results.pop(0)
        except:
            pass

    def feedback_callback(self, msg):
        fb = msg.feedback
        if fb:
            self.distance_remaining = fb.distance_remaining
            # Reset goal_sent flag when we receive updated feedback
            if self.goal_sent and self.distance_remaining is not None:
                self.goal_sent = False
    
    def forward_distance_callback(self, msg):
        self.forward_distance = msg.data


    def update_state(self):
        if self.state == "start":
            # Start state transitions directly to stop_and_see
            self.get_logger().info("State transition: start -> stop_and_see")
            self.state = "stop_and_see"
            self.stop_and_see_count = 0
            self.sign_results.clear()

        elif self.state == "stop_and_see":
            # Stop and take time to confirm the sign
            if self.stop_and_see_count < self.stop_and_see_duration:
                self.stop_and_see_count += 1
                return
            
            # Stop and see duration completed, make decision
            if self.forward_distance is not None:
                wall_distance_threshold = 0.4
                tolerance = 0.2
                
                if abs(self.forward_distance - wall_distance_threshold) <= tolerance:
                    # Close to wall - check confirmed sign
                    if self.confirmed_sign == 5:  # Goal
                        self.get_logger().info("Reached Goal! Staying idle.")
                        self.state = "idle"
                        return
                    elif self.confirmed_sign in [1, 2, 3, 4]:  # Turn signs
                        # Calculate new target yaw based on sign
                        if self.confirmed_sign == 1:  # Left
                            self.target_yaw = self.target_yaw + math.radians(90)
                        elif self.confirmed_sign == 2:  # Right
                            self.target_yaw = self.target_yaw + math.radians(-90)
                        elif self.confirmed_sign == 3:  # TurnAround
                            self.target_yaw = self.target_yaw + math.radians(180)
                        elif self.confirmed_sign == 4:  # Stop
                            self.target_yaw = self.target_yaw + math.radians(180)
                        
                        # Update target_pose orientation to match new target_yaw
                        self.target_pose.pose.orientation.w = math.cos(self.target_yaw / 2)
                        self.target_pose.pose.orientation.x = 0.0
                        self.target_pose.pose.orientation.y = 0.0
                        self.target_pose.pose.orientation.z = math.sin(self.target_yaw / 2)
                        
                        self.get_logger().info(f"State transition: stop_and_see -> turning ({sign_name[self.confirmed_sign]})")
                        self.state = "turning"
                        self.turning_complete = False
                        return
                    else:
                        self.get_logger().info("Near wall but no valid sign confirmed, going straight")
                else:
                    print(f"Not close to wall, {self.forward_distance:.2f}m")
                # Not close to wall or no valid sign - go straight
                self.get_logger().info("State transition: stop_and_see -> go_straight")
                self.state = "go_straight"
                self.target_pose = self.move_forward(self.target_pose, self.step_length)
                self.goal_sent = True
            else:
                self.get_logger().warn("No forward distance data available, going straight")
                self.state = "go_straight"
                self.target_pose = self.move_forward(self.target_pose, self.step_length)
                self.goal_sent = True

        elif self.state == "turning":
            # Check if turning is complete using yaw difference and velocity
            if self.turning_complete:
                self.get_logger().info("State transition: turning -> stop_and_see")
                self.state = "stop_and_see"
                self.stop_and_see_count = 0
                self.sign_results.clear()

        elif self.state == "go_straight":
            # Check if step is complete
            if (self.distance_remaining is not None and self.distance_remaining <= 0.07 and 
                self.no_vel() and not self.goal_sent):
                self.get_logger().info("State transition: go_straight -> stop_and_see")
                self.state = "stop_and_see"
                self.stop_and_see_count = 0
    def check_state_timeout(self):
        """Check if we're stuck in a state for too long and force transition to stop_and_see"""
        if self.last_state != self.state:
            # State changed, reset timeout counter
            self.state_timeout_count = 0
            self.last_state = self.state
        else:
            # Same state, increment counter
            self.state_timeout_count += 1
            
        # Check if we've been in the same state too long (except stop_and_see and idle)
        if (self.state_timeout_count >= self.state_timeout_limit and 
            self.state not in ["stop_and_see", "idle"]):
            self.get_logger().warn(f"State timeout! Forcing transition from {self.state} -> stop_and_see")
            self.state = "stop_and_see"
            self.stop_and_see_count = 0
            self.state_timeout_count = 0
            return True
        return False
    
    def no_vel(self):
        
        linear_vel = math.sqrt(self.cmd_vel.linear.x**2 + self.cmd_vel.linear.y**2 + self.cmd_vel.linear.z**2)
        angular_vel = math.sqrt(self.cmd_vel.angular.x**2 + self.cmd_vel.angular.y**2 + self.cmd_vel.angular.z**2)
        return linear_vel < 0.0001 and angular_vel < 0.0001

    def control(self):
        if self.state == "idle":
            return
        
        elif self.state == "stop_and_see":
            # Stop the robot - don't publish any goals
            return
            
        elif self.state == "turning":
            if not self.turning_complete:
                # Publish target pose with new orientation to nav2
                goal_pose = PoseStamped()
                goal_pose.header.frame_id = 'map'
                goal_pose.header.stamp = self.get_clock().now().to_msg()
                goal_pose.pose.position = self.target_pose.pose.position
                goal_pose.pose.orientation.w = math.cos(self.target_yaw / 2)
                goal_pose.pose.orientation.x = 0.0
                goal_pose.pose.orientation.y = 0.0
                goal_pose.pose.orientation.z = math.sin(self.target_yaw / 2)
                
                self.goal_publisher.publish(goal_pose)
                
                # Check if turning is complete using yaw difference and velocity
                yaw_diff = abs(self.current_yaw - self.target_yaw)
                yaw_diff = (yaw_diff + math.pi) % (2 * math.pi) - math.pi  # Normalize to [-pi, pi]
                if abs(yaw_diff) < math.radians(10) and self.no_vel():
                    self.get_logger().info(f"Turn complete: current_yaw={math.degrees(self.current_yaw):.1f}°, target_yaw={math.degrees(self.target_yaw):.1f}°")
                    self.turning_complete = True
                    
        elif self.state == "go_straight":
            # Publish target pose for straight movement
            goal_pose = PoseStamped()
            goal_pose.header.frame_id = 'map'
            goal_pose.header.stamp = self.get_clock().now().to_msg()
            goal_pose.pose.position = self.target_pose.pose.position
            goal_pose.pose.orientation.w = math.cos(self.target_yaw / 2)
            goal_pose.pose.orientation.x = 0.0
            goal_pose.pose.orientation.y = 0.0
            goal_pose.pose.orientation.z = math.sin(self.target_yaw / 2)
            
            self.goal_publisher.publish(goal_pose)
    
    def control_loop(self):
        if not self.init_flag:
            self.get_logger().info("Initializing Maze Runner...")
            self.init_pose = self.get_current_pose()
            if self.init_pose:
                self.current_pose = self.target_pose = self.init_pose
                self.current_yaw = self.target_yaw = self.get_yaw_from_pose(self.init_pose)
                self.init_flag = True
            return
        # self.current_pose = self.get_current_pose()
        # self.current_yaw = self.get_yaw_from_pose(self.current_pose)
        # print("Current yaw:", self.current_yaw)
        self.current_pose = self.get_current_pose()
        self.current_yaw = self.get_yaw_from_pose(self.current_pose)
        self.update_sign_result()
        
        # Check for state timeout before updating state
        if not self.check_state_timeout():
            self.update_state()
        
        self.control()
        
        # Publish target pose and yaw for monitoring
        if self.target_pose is not None:
            target_pose_msg = PoseStamped()
            target_pose_msg.header.frame_id = 'map'
            target_pose_msg.header.stamp = self.get_clock().now().to_msg()
            target_pose_msg.pose = self.target_pose.pose
            self.target_pose_publisher.publish(target_pose_msg)
            
        if self.target_yaw is not None:
            target_yaw_msg = Float32()
            target_yaw_msg.data = self.target_yaw
            self.target_yaw_publisher.publish(target_yaw_msg)



def main(args=None):
    rclpy.init(args=args)
    maze_runner = MazeRunner()
    rclpy.spin(maze_runner)
    maze_runner.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
