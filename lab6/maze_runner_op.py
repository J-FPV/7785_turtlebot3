#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from std_msgs.msg import String
from tf2_ros import TransformListener, Buffer
import tf2_geometry_msgs
import math
import json
from rclpy.qos import QoSProfile, QoSHistoryPolicy, QoSReliabilityPolicy, QoSDurabilityPolicy
from sensor_msgs.msg import LaserScan


class MazeRunner(Node):
    def __init__(self):
        super().__init__('maze_runner')
        
        # Publisher: direct velocity commands instead of goal poses
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        # Keep sign classification subscriber
        self.sign_subscriber = self.create_subscription(
            String, '/sign_classification', self.sign_callback, 10)

        # TF for current pose / yaw
        qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL
        )

        # Distance to obstacle/sign straight ahead
        self.front_distance = None
        self.sign_trigger_distance = 0.5  # meters

        # Subscribe to LIDAR

        custom_qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1
        )

        self.create_subscription(LaserScan, '/scan', self.scan_callback, custom_qos_profile)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        # State machine
        self.state = "go_straight"
        self.current_pose = None

        # Sign handling
        self.sign_results = []
        self.confirmed_sign = None

        # Turning targets
        self.target_angle = 0.0
        self.turning_complete = False

        # Stop timing (how long to stay stopped before turning)
        self.stop_cycles = 0
        self.stop_duration_cycles = 10   # 10 * 0.2 s = 2 seconds

        # Timer at 5 Hz
        self.timer = self.create_timer(0.2, self.state_machine)

        self.initialize_flag = True

    def scan_callback(self, msg: LaserScan):
        # Index corresponding to angle 0 (straight ahead)
        try:
            front_index = int((0.0 - msg.angle_min) / msg.angle_increment)
        except ZeroDivisionError:
            self.front_distance = None
            return

        # Take a small window around the front (e.g. ±10°)
        angle_window = math.radians(10.0)
        window_size = int(angle_window / msg.angle_increment)

        start = max(0, front_index - window_size)
        end = min(len(msg.ranges), front_index + window_size + 1)

        window_ranges = [
            r for r in msg.ranges[start:end]
            if not math.isinf(r) and not math.isnan(r)
        ]

        if window_ranges:
            self.front_distance = min(window_ranges)
        else:
            self.front_distance = None

    def get_current_pose(self):
        try:
            transform = self.tf_buffer.lookup_transform(
                'odom',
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
    
    def get_current_yaw(self, pose):
        q = pose.pose.orientation
        return math.atan2(2.0*(q.w*q.z + q.x*q.y), 1.0-2.0*(q.y*q.y + q.z*q.z))
    
    def sign_callback(self, msg):
        if self.initialize_flag:
            return
        try:
            data = json.loads(msg.data)
            class_id = data.get('class_id', 0)
            confidence = data.get('confidence', 0.0)

            # self.get_logger().info(f"Sign msg: class_id={class_id}, conf={confidence:.2f}")

            if class_id == 0 or confidence < 0.8:
                return

            # Just remember the last good sign
            self.confirmed_sign = class_id
            self.get_logger().info(f"Confirmed sign: {class_id}")

        except Exception as e:
            self.get_logger().warn(f"Failed to parse sign msg: {e}")
    
    def check_sign_confirmation(self):
        if len(self.sign_results) < 10:
            return None
        
        recent_results = self.sign_results[-10:]
        valid_results = [
            r for r in recent_results
            if r.get('class_id', 0) != 0 and r.get('confidence', 0) > 0.8
        ]
        
        if len(valid_results) >= 10:
            class_counts = {}
            for result in valid_results:
                class_id = result['class_id']
                class_counts[class_id] = class_counts.get(class_id, 0) + 1
            
            if class_counts:
                most_common_class = max(class_counts.items(), key=lambda x: x[1])
                if most_common_class[1] >= 5:
                    return most_common_class[0]
        return None
    
    def execute_turn(self, target_angle):
        if self.initialize_flag:
            return
        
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
        
        # If close enough to target angle, stop turning
        if abs(angle_diff) <= math.radians(1):
            self.turning_complete = True
            stop_twist = Twist()
            self.cmd_vel_pub.publish(stop_twist)
            return
        
        # Simple P-controller for angular velocity
        k_angular = 0.5
        angular_z = k_angular * angle_diff
        # angular_z = 0.5

        # Limit max angular speed
        max_ang_speed = 0.4  # rad/s
        angular_z = max(-max_ang_speed, min(max_ang_speed, angular_z))

        twist = Twist()
        twist.linear.x = 0.0
        twist.angular.z = angular_z
        self.cmd_vel_pub.publish(twist)
    
    def state_machine(self):
        if self.initialize_flag:
            current_pose = self.get_current_pose()
            if current_pose:
                self.initialize_flag = False
                current_yaw = self.get_current_yaw(current_pose)
                self.get_logger().info(f"Maze Runner initialized with current pose. yaw: {math.degrees(current_yaw):.2f}°")
            else:
                self.get_logger().info("Waiting for initial pose...")
                return

        current_pose = self.get_current_pose()
        self.get_logger().info(f"Current yaw: {self.get_current_yaw(current_pose)}")
        if not current_pose:
            print("Waiting for current pose...")
            return
        
        if self.state == "go_straight":
            # Drive forward with constant speed
            twist = Twist()
            twist.linear.x = 0.12  # m/s forward
            twist.angular.z = 0.0
            self.cmd_vel_pub.publish(twist)
            
            # Only act on the sign when close enough to the wall/sign
            if (self.confirmed_sign is not None and
                    self.front_distance is not None and
                    self.front_distance <= self.sign_trigger_distance):

                self.get_logger().info(
                    f"Sign {self.confirmed_sign} triggered at "
                    f"{self.front_distance:.2f} m -> STOP"
                )

                self.state = "stop"
                self.stop_cycles = 0
        
        elif self.state == "stop":
            # Send zero velocity to stop the robot
            twist = Twist()
            self.cmd_vel_pub.publish(twist)
            self.stop_cycles += 1

            # After staying stopped for some time, decide what to do
            if self.stop_cycles >= self.stop_duration_cycles:
                current_yaw = self.get_current_yaw(current_pose)

                if self.confirmed_sign == 1:  # Left
                    self.target_angle = current_yaw + math.radians(90)
                elif self.confirmed_sign == 2:  # Right
                    self.target_angle = current_yaw + math.radians(-90)
                elif self.confirmed_sign == 3:  # TurnAround
                    self.target_angle = current_yaw + math.radians(180)
                elif self.confirmed_sign == 4:  # Stop (treat as turn-around or just stay)
                    self.target_angle = current_yaw + math.radians(180)
                elif self.confirmed_sign == 5:  # Goal
                    self.get_logger().info("Reached Goal! Staying idle.")
                    self.state = "idle"
                    return

                if self.confirmed_sign in [1, 2, 3, 4]:
                    self.turning_complete = False
                    self.get_logger().info(
                        f"State transition: stop -> turning "
                        f"(angle: {math.degrees(self.target_angle):.1f}°)"
                    )
                    self.state = "turning"
        
        elif self.state == "turning":
            if not self.turning_complete:
                self.execute_turn(self.target_angle)
            else:
                # Ensure robot is fully stopped after completing the turn
                twist = Twist()
                self.cmd_vel_pub.publish(twist)

                self.get_logger().info(
                    "State transition: turning -> go_straight (turn completed)"
                )
                self.state = "go_straight"
                # self.confirmed_sign = None

        elif self.state == "idle":
            # Goal reached: keep robot stopped
            twist = Twist()
            self.cmd_vel_pub.publish(twist)
            # No state transition


def main(args=None):
    rclpy.init(args=args)
    maze_runner = MazeRunner()
    rclpy.spin(maze_runner)
    maze_runner.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
