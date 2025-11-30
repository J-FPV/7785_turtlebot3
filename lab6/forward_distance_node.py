#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32
import math

class ForwardDistanceNode(Node):
    def __init__(self):
        super().__init__('forward_distance_node')
        
        # Subscribe to laser scan data
        self.scan_subscriber = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, 10)
        
        # Publisher for forward distance
        self.distance_publisher = self.create_publisher(
            Float32, '/forward_distance', 10)
        
        self.get_logger().info("Forward Distance Node started")

    def scan_callback(self, msg):
        """
        Process laser scan data and calculate forward distance
        """
        # Get the number of laser scan points
        num_ranges = len(msg.ranges)
        
        if num_ranges == 0:
            self.get_logger().warn("Empty laser scan received")
            return
        
        # Calculate the angle increment and find the center index (forward direction)
        angle_increment = msg.angle_increment
        angle_min = msg.angle_min
        
        # Find the index corresponding to 0 radians (forward direction)
        forward_angle = 0.0
        forward_index = int((forward_angle - angle_min) / angle_increment)
        
        # Clamp the index to valid range
        forward_index = max(0, min(forward_index, num_ranges - 1))
        
        # Get distance readings around the forward direction (average a few points for stability)
        # Use a small window around the forward direction
        window_size = 5  # Average 5 points around forward direction
        start_idx = max(0, forward_index - window_size // 2)
        end_idx = min(num_ranges, forward_index + window_size // 2 + 1)
        
        valid_distances = []
        for i in range(start_idx, end_idx):
            distance = msg.ranges[i]
            # Filter out invalid readings (inf, nan, or out of range)
            if (distance >= msg.range_min and 
                distance <= msg.range_max and 
                not math.isinf(distance) and 
                not math.isnan(distance)):
                valid_distances.append(distance)
        
        if valid_distances:
            # Use the minimum distance from the valid readings
            forward_distance = min(valid_distances)
        else:
            # If no valid readings, use max range as fallback
            forward_distance = msg.range_max
            self.get_logger().warn("No valid forward distance readings")
        
        # Publish the forward distance
        distance_msg = Float32()
        distance_msg.data = forward_distance
        self.distance_publisher.publish(distance_msg)
        
        # Optional: Log the distance for debugging
        self.get_logger().debug(f"Forward distance: {forward_distance:.3f}m")

def main(args=None):
    rclpy.init(args=args)
    node = ForwardDistanceNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Forward Distance Node shutting down")
    
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()