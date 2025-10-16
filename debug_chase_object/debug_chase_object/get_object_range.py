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
            custom_qos_profile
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
        
        # LiDAR parameters
        self.min_distance = 0.05  # Minimum valid distance (meters)
        self.max_distance = 8.0  # Maximum valid distance (meters)

        self.target_distance = 0.53
        
        self.get_logger().info('Get Object Range Node initialized')

    def bearing_callback(self, msg):
        """Store the latest bearing data and publish sensor data"""
        # Store 0 as None to indicate no object detected
        self.current_bearing = msg.data if msg.data != 0.0 else None
        
        # Publish sensor data when bearing is updated
        self.publish_sensor_data()
        
    def scan_callback(self, msg):
        """Store the latest laser scan data and publish sensor data"""
        self.current_scan = msg
        
        # Publish sensor data when scan is updated (only if we have bearing data)
        if self.current_bearing is not None:
            self.publish_sensor_data()

    def get_distance_at_bearing(self, bearing, scan_msg: LaserScan):
        """Get distance measurement at specific bearing - use median of small range"""
        # Calculate the index corresponding to the bearing
        if bearing >= 0:
            center_index = int((bearing - scan_msg.angle_min) / scan_msg.angle_increment)
        else:
            center_index = int((bearing + 2 * math.pi - scan_msg.angle_min) / scan_msg.angle_increment)
        
        # Clamp center index to valid range
        center_index = max(0, min(center_index, len(scan_msg.ranges) - 1))
        
        # Define range around center index (e.g., ±2 indices for small range)
        range_size = 2
        start_index = max(0, center_index - range_size)
        end_index = min(len(scan_msg.ranges), center_index + range_size + 1)
        
        # Get distances in the range
        distances_in_range = []
        for i in range(start_index, end_index):
            distance = scan_msg.ranges[i]
            # Only include valid distances
            if (not math.isnan(distance) and 
                not math.isinf(distance) and 
                distance >= self.min_distance and 
                distance <= self.max_distance):
                distances_in_range.append(distance)
        
        # Return None if no valid distances found
        if len(distances_in_range) == 0:
            return None
        
        # Return median of valid distances
        distances_in_range.sort()
        median_distance = distances_in_range[len(distances_in_range) // 2]
        
        return median_distance

    def publish_sensor_data(self):
        """Publish the latest sensor data as errors"""
        # If no bearing data, publish None (represented as NaN)
        if self.current_bearing is None:
            angular_error_msg = Float32()
            angular_error_msg.data = float('nan')  # Use NaN to represent None
            self.angular_error_publisher.publish(angular_error_msg)
            
            distance_error_msg = Float32()
            distance_error_msg.data = float('nan')  # Use NaN to represent None
            self.distance_error_publisher.publish(distance_error_msg)
            
            self.get_logger().debug('No bearing data - published NaN for both errors')
            return
        
        # Calculate distance at bearing
        distance = None
        if self.current_scan is not None:
            distance = self.get_distance_at_bearing(self.current_bearing, self.current_scan)
            
        # Publish angular error (bearing itself)
        angular_error_msg = Float32()
        angular_error_msg.data = self.current_bearing
        self.angular_error_publisher.publish(angular_error_msg)
        
        # Publish distance error
        distance_error_msg = Float32()
        if distance is not None:
            distance_error_msg.data = distance - self.target_distance
        else:
            distance_error_msg.data = float('nan')  # Use NaN when no valid distance
        self.distance_error_publisher.publish(distance_error_msg)
        
        self.get_logger().debug(
            f'Published sensor data - Angular: {self.current_bearing:.3f} rad, '
            f'Distance: {distance if distance is not None else "None"} m'
        )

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