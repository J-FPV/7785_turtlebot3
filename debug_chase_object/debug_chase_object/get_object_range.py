#!/usr/bin/env python3

# Authors: Shaoyu Zeng, Shanyu Jiang

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32
import math
import numpy as np
from collections import deque
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy, QoSHistoryPolicy


class GetObjectRangeNode(Node):
    def __init__(self):
        super().__init__('get_object_range_node')
        
        custom_qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1
        )

        self.scan_subscription = self.create_subscription(
            LaserScan,
            '/scan',
            self.scan_callback,
            10,
        )
        
        self.bearing_subscription = self.create_subscription(
            Float32,
            '/object/bearing',
            self.bearing_callback,
            custom_qos_profile
        )
        
        self.angular_error_publisher = self.create_publisher(
            Float32,
            '/object/angular_error',
            custom_qos_profile
        )
        self.distance_error_publisher = self.create_publisher(
            Float32,
            '/object/distance_error',
            custom_qos_profile
        )
        
        # State variables
        self.current_bearing = None
        self.current_scan = None
        self.target_distance = 0.30  # Target distance to maintain (meters)
        
        # Filter parameters
        self.distance_filter = deque(maxlen=5)  # Moving average filter
        self.angular_filter = deque(maxlen=3)   # Moving average filter
        
        # Bearing search parameters
        self.bearing_search_width = math.radians(10)  # Search width around bearing
        self.min_distance = 0.1  # Minimum valid distance (meters)
        self.max_distance = 3.0  # Maximum valid distance (meters)
        
        self.get_logger().info('Get Object Range Node initialized')

    def bearing_callback(self, msg):
        self.current_bearing = msg.data
        self.get_logger().info(f'Received bearing: {self.current_bearing:.3f} rad ({math.degrees(self.current_bearing):.1f} deg)')
        
        # Process range calculation if we have both bearing and scan data
        if self.current_scan is not None:
            self.calculate_and_publish_errors()

    def scan_callback(self, msg):
        """Update the current laser scan data"""
        self.current_scan = msg
        
        # Process range calculation if we have both bearing and scan data
        if self.current_bearing is not None:
            self.calculate_and_publish_errors()

    def get_distance_at_bearing(self, bearing, scan_msg: LaserScan):
        """Get distance measurement at specific bearing - read exact index"""
        # Calculate the index corresponding to the bearing
        if bearing >= 0:
            center_index = int((bearing - scan_msg.angle_min) / scan_msg.angle_increment)
        else:
            center_index = int((bearing + 2 * math.pi - scan_msg.angle_min) / scan_msg.angle_increment)
        
        # Clamp index to valid range
        center_index = max(0, min(center_index, len(scan_msg.ranges) - 1))
        
        # Get the distance at this exact index
        distance = scan_msg.ranges[center_index]
        
        # Check if distance is valid
        if (math.isnan(distance) or 
            math.isinf(distance) or 
            distance < self.min_distance or 
            distance > self.max_distance):
            return None
        
        return distance

    def apply_distance_filter(self, distance):
        """Apply moving average filter to distance measurement"""
        self.distance_filter.append(distance)
        return sum(self.distance_filter) / len(self.distance_filter)

    def apply_angular_filter(self, angular_error):
        """Apply moving average filter to angular error"""
        self.angular_filter.append(angular_error)
        return sum(self.angular_filter) / len(self.angular_filter)

    def calculate_and_publish_errors(self):
        """Calculate and publish angular and distance errors"""
        try:
            raw_distance = self.get_distance_at_bearing(self.current_bearing, self.current_scan)
            
            if raw_distance is None:
                self.get_logger().warn(f'No valid distance found at bearing {self.current_bearing:.3f} rad')
                return
            
            # Apply distance filtering
            filtered_distance = self.apply_distance_filter(raw_distance)
            
            # Calculate distance error (positive = too far, negative = too close)
            distance_error = filtered_distance - self.target_distance
            
            # Calculate angular error (the bearing itself is the angular error)
            # Positive = object is to the left, negative = object is to the right
            angular_error = self.apply_angular_filter(self.current_bearing)
            
            # Publish angular error
            angular_msg = Float32()
            angular_msg.data = angular_error
            self.angular_error_publisher.publish(angular_msg)
            
            # Publish distance error
            distance_msg = Float32()
            distance_msg.data = distance_error
            self.distance_error_publisher.publish(distance_msg)
            
            self.get_logger().info(
                f'Published errors - Angular: {angular_error:.3f} rad ({math.degrees(angular_error):.1f} deg), '
                f'Distance: {distance_error:.3f} m (measured: {filtered_distance:.3f} m, target: {self.target_distance:.3f} m)'
            )
            
        except Exception as e:
            self.get_logger().error(f'Error calculating errors: {str(e)}')

def main(args=None):
    rclpy.init(args=args)
    
    get_object_range_node = GetObjectRangeNode()
    
    try:
        rclpy.spin(get_object_range_node)
    except KeyboardInterrupt:
        pass
    finally:
        get_object_range_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()