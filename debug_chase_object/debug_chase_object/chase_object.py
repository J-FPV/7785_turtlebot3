#!/usr/bin/env python3

# Authors: Shaoyu Zeng, Shanyu Jiang

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32
from geometry_msgs.msg import Twist
import time
import math
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy, QoSHistoryPolicy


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
            kp=0.1,
            ki=0.0,
            kd=0.05,
            output_min=-2,
            output_max=2
        )
        
        # Distance PID (for linear control)
        self.distance_pid = PIDController(
            kp=0.1,
            ki=0.00,
            kd=0.1,
            output_min=-0.5,
            output_max=0.5
        )
        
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
        """Store angular error data"""
        # Store NaN as None, otherwise store the value
        self.current_angular_error = msg.data if not math.isnan(msg.data) else None
        self.get_logger().debug(f'Received angular error: {self.current_angular_error}')

    def distance_error_callback(self, msg):
        """Store distance error data"""
        # Store NaN as None, otherwise store the value
        self.current_distance_error = msg.data if not math.isnan(msg.data) else None
        self.get_logger().debug(f'Received distance error: {self.current_distance_error}')

    def control_loop(self):
        """Timer-based control loop running at 20Hz"""
        current_time = time.time()
        
        # Get current measurements and reset to None after use
        angular_error = self.current_angular_error
        distance_error = self.current_distance_error
        
        # Reset measurements to None after reading
        self.current_angular_error = None
        self.current_distance_error = None
        
        # Treat None measurements as 0 (no error/stop signal)
        if angular_error is None:
            angular_error = 0.0
        if distance_error is None:
            distance_error = 0.0
            
        try:
            # Update PID controllers
            angular_output = self.angular_pid.update(angular_error, current_time)
            distance_output = self.distance_pid.update(distance_error, current_time)
            
            # Apply control logic
            linear_velocity = 0.0
            angular_velocity = 0.0
            
            # Angular control (rotation to face the object)
            if abs(angular_error) > self.angular_error_threshold:
                angular_velocity = -angular_output  # Negative because we want to turn towards the object
            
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