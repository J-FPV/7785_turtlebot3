#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from std_msgs.msg import String
from nav2_msgs.action._navigate_to_pose import NavigateToPose_FeedbackMessage
from tf2_ros import TransformListener, Buffer
import tf2_geometry_msgs
import math
import json
from rclpy.qos import QoSProfile, QoSHistoryPolicy, QoSReliabilityPolicy, QoSDurabilityPolicy


class MazeRunner(Node):
    def __init__(self):
        super().__init__('maze_runner')
        
        self.goal_publisher = self.create_publisher(PoseStamped, '/goal_pose', 10)
        self.sign_subscriber = self.create_subscription(
            String, '/sign_classification', self.sign_callback, 10)
        self.feedback_subscriber = self.create_subscription(
            NavigateToPose_FeedbackMessage, '/navigate_to_pose/_action/feedback',
            self.feedback_callback, 1)
        qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL
        )

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        self.state = "go_straight"
        self.current_pose = None
        self.remaining_distance = None
        self.arrival_threshold = 0.04
        
        self.sign_results = []
        self.confirmed_sign = None
        self.target_angle = 0.0
        self.turning_complete = False
        
        self.timer = self.create_timer(0.2, self.state_machine)  # 5Hz
        
    def get_current_pose(self):
        try:
            # now = rclpy.time.Time()

            transform = self.tf_buffer.lookup_transform(
                'map',
                'base_footprint',
                time=rclpy.time.Time(),
                # timeout=rclpy.duration.Duration(seconds=0.2)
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
    
    def get_current_yaw(self, pose):
        q = pose.pose.orientation
        return math.atan2(2.0*(q.w*q.z + q.x*q.y), 1.0-2.0*(q.y*q.y + q.z*q.z))
    
    def create_goal_pose(self, x, y, yaw):
        goal = PoseStamped()
        goal.header.frame_id = 'map'
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.pose.position.x = x
        goal.pose.position.y = y
        goal.pose.position.z = 0.0
        goal.pose.orientation.x = 0.0
        goal.pose.orientation.y = 0.0
        goal.pose.orientation.z = math.sin(yaw / 2.0)
        goal.pose.orientation.w = math.cos(yaw / 2.0)
        return goal
    
    def sign_callback(self, msg):
        try:
            data = json.loads(msg.data)
            self.sign_results.append(data)
            if len(self.sign_results) > 100:
                self.sign_results.pop(0)
        except:
            pass
    
    def feedback_callback(self, msg):
        self.remaining_distance = msg.feedback.distance_remaining
    
    def check_sign_confirmation(self):
        if len(self.sign_results) < 100:
            return None
        
        recent_results = self.sign_results[-100:]
        valid_results = [r for r in recent_results if r.get('class_id', 0) != 0 and r.get('confidence', 0) > 0.8]
        
        if len(valid_results) >= 100:
            class_counts = {}
            for result in valid_results:
                class_id = result['class_id']
                class_counts[class_id] = class_counts.get(class_id, 0) + 1
            
            if class_counts:
                most_common_class = max(class_counts.items(), key=lambda x: x[1])
                if most_common_class[1] >= 50:
                    return most_common_class[0]
        return None
    
    def execute_turn(self, target_angle):
        current_pose = self.get_current_pose()
        if not current_pose:
            return
        
        current_yaw = self.get_current_yaw(current_pose)
        
        # Normalize angle difference to [-pi, pi]
        angle_diff = target_angle - current_yaw
        while angle_diff > math.pi:
            angle_diff -= 2 * math.pi
        while angle_diff < -math.pi:
            angle_diff += 2 * math.pi
        
        # Check if close enough to target angle (within 5 degrees)
        if abs(angle_diff) <= math.radians(5):
            self.turning_complete = True
            return
        
        # Send goal with target absolute angle
        goal_pose = self.create_goal_pose(
            current_pose.pose.position.x,
            current_pose.pose.position.y,
            target_angle
        )
        self.goal_publisher.publish(goal_pose)
    
    def state_machine(self):
        current_pose = self.get_current_pose()
        if not current_pose:
            print("Waiting for current pose...")
            return
        
        if self.state == "go_straight":
            current_yaw = self.get_current_yaw(current_pose)
            goal_x = current_pose.pose.position.x + 0.2 * math.cos(current_yaw)
            goal_y = current_pose.pose.position.y + 0.2 * math.sin(current_yaw)
            
            goal_pose = self.create_goal_pose(goal_x, goal_y, current_yaw)
            self.goal_publisher.publish(goal_pose)
            
            confirmed_sign = self.check_sign_confirmation()
            if confirmed_sign:
                self.confirmed_sign = confirmed_sign
                self.get_logger().info(f"State transition: go_straight -> stop (detected sign: {confirmed_sign})")
                self.state = "stop"
                self.sign_results.clear()
        
        elif self.state == "stop":
            if self.remaining_distance is not None and self.remaining_distance < self.arrival_threshold:
                current_yaw = self.get_current_yaw(current_pose)
                if self.confirmed_sign == 1:  # Left
                    self.target_angle = current_yaw + math.radians(90)
                elif self.confirmed_sign == 2:  # Right
                    self.target_angle = current_yaw + math.radians(-90)
                elif self.confirmed_sign == 3:  # TurnAround
                    self.target_angle = current_yaw + math.radians(180)
                elif self.confirmed_sign == 4:  # Stop
                    self.target_angle = current_yaw + math.radians(180)
                elif self.confirmed_sign == 5:  # Goal
                    self.get_logger().info("Reached Goal! Staying idle.")
                    return
                
                self.turning_complete = False
                self.get_logger().info(f"State transition: stop -> turning (angle: {math.degrees(self.target_angle):.1f}°)")
                self.state = "turning"
        
        elif self.state == "turning":
            if not self.turning_complete:
                self.execute_turn(self.target_angle)
            else:
                # Wait for robot to stop moving after completing the turn
                # Then transition back to go_straight
                self.get_logger().info("State transition: turning -> go_straight (turn completed)")
                self.state = "go_straight"
                self.confirmed_sign = None


def main(args=None):
    rclpy.init(args=args)
    maze_runner = MazeRunner()
    rclpy.spin(maze_runner)
    maze_runner.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
