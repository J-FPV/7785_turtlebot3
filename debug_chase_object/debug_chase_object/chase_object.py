#!/usr/bin/env python3

# Authors: Shaoyu Zeng, Shanyu Jiang

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32
from geometry_msgs.msg import Twist
import time
import math
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy, QoSHistoryPolicy


class LowPassFilter:
    """Simple first-order low-pass filter"""
    def __init__(self, alpha=0.7):
        """
        Initialize low-pass filter
        alpha: filter coefficient (0 < alpha <= 1)
               alpha = 1: no filtering (pass through)
               alpha close to 0: heavy filtering (slow response)
        """
        self.alpha = alpha
        self.filtered_value = 0.0
        self.initialized = False
    
    def update(self, new_value):
        """Update filter with new value"""
        if not self.initialized:
            self.filtered_value = new_value
            self.initialized = True
        else:
            self.filtered_value = self.alpha * new_value + (1 - self.alpha) * self.filtered_value
        return self.filtered_value
    
    def reset(self):
        """Reset filter state"""
        self.filtered_value = 0.0
        self.initialized = False


class PIDController:
    """Simple PID Controller implementation"""
    def __init__(self, kp, ki, kd, output_min=-1.0, output_max=1.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_min = output_min
        self.output_max = output_max
        
        # Internal state
        self.previous_error = 0.0
        self.integral = 0.0
        self.previous_time = None
        
    def reset(self):
        """Reset PID controller state"""
        self.previous_error = 0.0
        self.integral = 0.0
        self.previous_time = None
        
    def update(self, error, current_time):
        """Update PID controller with new error"""
        if self.previous_time is None:
            self.previous_time = current_time
            self.previous_error = error
            return 0.0
        
        # Calculate time delta
        dt = current_time - self.previous_time
        if dt <= 0:
            return 0.0
        
        # Proportional term
        proportional = self.kp * error
        
        # Integral term
        self.integral += error * dt
        integral = self.ki * self.integral
        
        # Derivative term
        derivative = self.kd * (error - self.previous_error) / dt
        
        # Calculate output
        output = proportional + integral + derivative
        
        # Clamp output to limits
        output = max(self.output_min, min(self.output_max, output))
        
        # Update state for next iteration
        self.previous_error = error
        self.previous_time = current_time
        
        return output

class ChaseObjectNode(Node):
    def __init__(self):
        super().__init__('chase_object_node')        
        custom_qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1
        )
        
        # Subscribers
        self.angular_error_subscription = self.create_subscription(
            Float32,
            '/object/angular_error',
            self.angular_error_callback,
            custom_qos_profile
        )
        
        self.distance_error_subscription = self.create_subscription(
            Float32,
            '/object/distance_error',
            self.distance_error_callback,
            custom_qos_profile
        )
        
        # Publisher
        self.cmd_vel_publisher = self.create_publisher(
            Twist,
            '/cmd_vel',
            10
        )
        
        # PID Controllers
        # Angular PID (for rotation control)
        self.angular_pid = PIDController(
            kp=6,
            ki=0.0,
            kd=0.0,
            output_min=-4,
            output_max=4
        )
        
        # Distance PID (for linear control)
        self.distance_pid = PIDController(
            kp=1,
            ki=0.0,
            kd=0.0,
            output_min=-1,
            output_max=1
        )
        
        # Low-pass filters for smoothing sensor data
        self.angular_error_filter = LowPassFilter(alpha=0.8)
        self.distance_error_filter = LowPassFilter(alpha=0.8)
        
        # State variables
        self.current_angular_error = None
        self.current_distance_error = None
        self.last_update_time = None
        
        # Safety parameters
        self.max_linear_velocity = 0.3   # Maximum forward/backward velocity (m/s)
        self.max_angular_velocity = 1.0  # Maximum rotational velocity (rad/s)
        self.min_distance_for_movement = 0.2  # Minimum distance before stopping (m)
        
        # Control parameters
        self.angular_error_threshold = 0.05  # Stop rotating when error is small (rad)
        self.distance_error_threshold = 0.05  # Stop moving when error is small (m)
        
        # Timer for control loop
        self.control_timer = self.create_timer(0.05, self.control_loop)  # 20 Hz control loop
        
        self.get_logger().info('Chase Object Node initialized')
        self.get_logger().info(f'Angular PID: Kp={self.angular_pid.kp}, Ki={self.angular_pid.ki}, Kd={self.angular_pid.kd}')
        self.get_logger().info(f'Distance PID: Kp={self.distance_pid.kp}, Ki={self.distance_pid.ki}, Kd={self.distance_pid.kd}')

    def angular_error_callback(self, msg):
        """Store angular error data with filtering"""
        # Use 0.0 for invalid/NaN values, otherwise use the received value
        raw_value = 0.0 if math.isnan(msg.data) else msg.data
        
        # Apply low-pass filter
        filtered_value = self.angular_error_filter.update(raw_value)
        self.current_angular_error = filtered_value
        
        self.get_logger().debug(f'Angular error - Raw: {raw_value:.3f}, Filtered: {filtered_value:.3f}')

    def distance_error_callback(self, msg):
        """Store distance error data with filtering"""
        # Use 0.0 for invalid/NaN values, otherwise use the received value
        raw_value = 0.0 if math.isnan(msg.data) else msg.data
        
        # Apply low-pass filter
        filtered_value = self.distance_error_filter.update(raw_value)
        self.current_distance_error = filtered_value
        
        self.get_logger().debug(f'Distance error - Raw: {raw_value:.3f}, Filtered: {filtered_value:.3f}')

    def control_loop(self):
        """Timer-based control loop running at 20Hz"""
        current_time = time.time()
        
        # Get current filtered measurements (already processed by filters)
        angular_error = self.current_angular_error if self.current_angular_error is not None else 0.0
        distance_error = self.current_distance_error if self.current_distance_error is not None else 0.0
            
        try:
            # Update PID controllers
            angular_output = self.angular_pid.update(angular_error, current_time)
            distance_output = self.distance_pid.update(distance_error, current_time)
            
            # Apply control logic
            linear_velocity = 0.0
            angular_velocity = 0.0
            
            # Angular control (rotation to face the object)
            if abs(angular_error) > self.angular_error_threshold:
                angular_velocity = angular_output  # Negative because we want to turn towards the object
            
            # Distance control (move forward/backward to maintain target distance)
            if abs(distance_error) > self.distance_error_threshold:
                # Only move forward/backward if we're reasonably aligned with the object
                if abs(angular_error) < 0.5:  # About 30 degrees
                    linear_velocity = distance_output
                    
                    # Safety check: don't move forward if too close
                    if (distance_error < -self.min_distance_for_movement and 
                        linear_velocity > 0):
                        linear_velocity = 0.0
            
            # Apply velocity limits
            linear_velocity = max(-self.max_linear_velocity, 
                                min(self.max_linear_velocity, linear_velocity))
            angular_velocity = max(-self.max_angular_velocity, 
                                 min(self.max_angular_velocity, angular_velocity))
            
            # Publish velocity command
            self.publish_cmd_vel(linear_velocity, angular_velocity)
            
            # Log control outputs
            if abs(linear_velocity) > 0.01 or abs(angular_velocity) > 0.01:
                self.get_logger().info(
                    f'Control output - Linear: {linear_velocity:.3f} m/s, '
                    f'Angular: {angular_velocity:.3f} rad/s '
                    f'(Errors - Angular: {angular_error:.3f} rad, '
                    f'Distance: {distance_error:.3f} m)'
                )
            
        except Exception as e:
            self.get_logger().error(f'Error in control loop: {str(e)}')
            self.publish_cmd_vel(0.0, 0.0)

    def publish_cmd_vel(self, linear_x, angular_z):
        """Publish velocity command to the robot"""
        twist_msg = Twist()
        twist_msg.linear.x = linear_x
        twist_msg.linear.y = 0.0
        twist_msg.linear.z = 0.0
        twist_msg.angular.x = 0.0
        twist_msg.angular.y = 0.0
        twist_msg.angular.z = angular_z
        
        self.cmd_vel_publisher.publish(twist_msg)

def main(args=None):
    rclpy.init(args=args)
    
    chase_object_node = ChaseObjectNode()
    
    try:
        rclpy.spin(chase_object_node)
    except KeyboardInterrupt:
        # Stop the robot on shutdown
        chase_object_node.publish_cmd_vel(0.0, 0.0)
        chase_object_node.get_logger().info('Shutting down - stopping robot')
    finally:
        chase_object_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()