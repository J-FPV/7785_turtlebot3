#!/usr/bin/env python3

# Authors: Shaoyu Zeng, Shanyu Jiang

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image
from geometry_msgs.msg import Point
from std_msgs.msg import Header
import cv2
from cv_bridge import CvBridge
import numpy as np
import math

# Custom message for detected balls
from geometry_msgs.msg import PointStamped
from rclpy.qos import QoSProfile,QoSDurabilityPolicy,QoSReliabilityPolicy,QoSHistoryPolicy

class BallFinderNode(Node):
    def __init__(self):
        super().__init__('ball_finder_node')
        
        # ROS2 setup
        self.bridge = CvBridge()
        
        # QoS profile
        custom_qos_profile=QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1
        )

        # Subscribers
        self.image_subscription = self.create_subscription(
            CompressedImage,
            '/image_raw/compressed',  # Change this to your camera topic
            self.image_callback,
            custom_qos_profile
        )
        
        # Publishers
        self.ball_publisher = self.create_publisher(
            PointStamped,
            '/detected_ball_position',
            10
        )
        
        # Optional: Publish debug image
        self.debug_image_publisher = self.create_publisher(
            Image,
            '/ball_finder/debug_image',
            10
        )
        
        # Optional: Publish color filtered image for debugging
        self.filtered_image_publisher = self.create_publisher(
            Image,
            '/ball_finder/filtered_image',
            10
        )
        
        # Global tracking variables
        self.tracked_circles = []
        self.next_id = 0
        self.frame_count = 0
        
        # Tracking parameters
        self.CONFIDENCE_THRESHOLD = 10
        self.MAX_CONFIDENCE = 20
        self.CONFIDENCE_INCREASE = 0.8
        self.CONFIDENCE_DECREASE = 1.2
        self.DISTANCE_THRESHOLD = 300
        self.RADIUS_THRESHOLD = 50
        
        self.get_logger().info('Ball Finder Node initialized')

    def calculate_matching_error(self, circle1, circle2):
        x1, y1, r1 = circle1
        x2, y2, r2 = circle2
        center_distance = math.sqrt((x1 - x2)**2 + (y1 - y2)**2)
        radius_diff = abs(r1 - r2)
        return center_distance + radius_diff

    def update_tracking(self, new_circles):
        self.frame_count += 1
        if new_circles is None:
            new_circles = []
        
        matched_tracks = set()
        matched_detections = set()
        
        # Match new detections to existing tracked circles
        for i, new_circle in enumerate(new_circles):
            best_match = None
            best_error = float('inf')
            
            for j, tracked in enumerate(self.tracked_circles):
                if j in matched_tracks:
                    continue
                
                error = self.calculate_matching_error(new_circle, tracked['circle'])
                center_dist = math.sqrt((new_circle[0] - tracked['circle'][0])**2 + 
                                      (new_circle[1] - tracked['circle'][1])**2)
                radius_diff = abs(new_circle[2] - tracked['circle'][2])
                
                if (center_dist <= self.DISTANCE_THRESHOLD and 
                    radius_diff <= self.RADIUS_THRESHOLD and 
                    error < best_error):
                    best_error = error
                    best_match = j
            
            if best_match is not None:
                self.tracked_circles[best_match]['circle'] = new_circle
                self.tracked_circles[best_match]['confidence'] = min(
                    self.tracked_circles[best_match]['confidence'] + self.CONFIDENCE_INCREASE,
                    self.MAX_CONFIDENCE
                )
                matched_tracks.add(best_match)
                matched_detections.add(i)
        
        # Add new tracks for unmatched detections
        for i, new_circle in enumerate(new_circles):
            if i not in matched_detections:
                self.tracked_circles.append({
                    'id': self.next_id,
                    'circle': new_circle,
                    'confidence': self.CONFIDENCE_INCREASE
                })
                self.next_id += 1
        
        # Decrease confidence for unmatched tracks
        for i, tracked in enumerate(self.tracked_circles):
            if i not in matched_tracks:
                self.tracked_circles[i]['confidence'] -= self.CONFIDENCE_DECREASE
        
        self.tracked_circles = [t for t in self.tracked_circles if t['confidence'] > -5]

    def detect_balls(self, frame):
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Define color range for blue balls
        lower_blue = np.array([90, 50, 50])
        upper_blue = np.array([140, 255, 255])
        
        # Create mask for blue color
        mask = cv2.inRange(hsv, lower_blue, upper_blue)
        
        # Apply mask to original image
        filtered = cv2.bitwise_and(frame, frame, mask=mask)
        gray = cv2.cvtColor(filtered, cv2.COLOR_BGR2GRAY)
        smoothed = cv2.GaussianBlur(gray, (9, 9), 2)
        
        circles = cv2.HoughCircles(
            smoothed,
            cv2.HOUGH_GRADIENT,
            dp=0.7,
            minDist=50,
            param1=70,
            param2=40,
            minRadius=0,
            maxRadius=200,
        )
        
        detected_circles = []
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            detected_circles = [(x, y, r) for x, y, r in circles]
        
        self.update_tracking(detected_circles)
        return filtered

    def create_debug_image(self, frame):
        """Create debug image with tracked circles"""
        debug_frame = frame.copy()
        
        # Draw confident tracked circles
        for tracked in self.tracked_circles:
            if tracked['confidence'] >= self.CONFIDENCE_THRESHOLD:
                x, y, r = tracked['circle']
                confidence = tracked['confidence']
                
                cv2.circle(debug_frame, (x, y), r, (0, 255, 0), 2)
                cv2.circle(debug_frame, (x, y), 2, (0, 0, 255), 3)
                cv2.putText(debug_frame, f"ID:{tracked['id']} C:{confidence:.1f}", 
                           (x-30, y-r-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        # Draw low-confidence circles in yellow
        for tracked in self.tracked_circles:
            if 0 < tracked['confidence'] < self.CONFIDENCE_THRESHOLD:
                x, y, r = tracked['circle']
                cv2.circle(debug_frame, (x, y), r, (0, 255, 255), 1)
        
        return debug_frame

    def publish_ball_positions(self, stamp):
        """Publish positions of confident balls"""
        for tracked in self.tracked_circles:
            if tracked['confidence'] >= self.CONFIDENCE_THRESHOLD:
                x, y, r = tracked['circle']
                
                # Create PointStamped message
                point_msg = PointStamped()
                point_msg.header.stamp = stamp
                point_msg.header.frame_id = "camera_frame"  # Change to your camera frame
                point_msg.point.x = float(x)
                point_msg.point.y = float(y)
                point_msg.point.z = float(r)  # Using z for radius
                
                self.ball_publisher.publish(point_msg)
                
                self.get_logger().info(f'Published ball {tracked["id"]} at ({x}, {y}) with radius {r}')

    def image_callback(self, msg):
        try:
            # Convert ROS CompressedImage to OpenCV format
            cv_image = self.bridge.compressed_imgmsg_to_cv2(msg, "bgr8")
            
            # Detect balls
            filtered_image = self.detect_balls(cv_image)
            
            # Publish ball positions
            self.publish_ball_positions(msg.header.stamp)
            
            # Create and publish debug image
            debug_image = self.create_debug_image(cv_image)
            debug_msg = self.bridge.cv2_to_imgmsg(debug_image, "bgr8")
            debug_msg.header = msg.header
            self.debug_image_publisher.publish(debug_msg)
            
            # Publish color filtered image for debugging
            filtered_msg = self.bridge.cv2_to_imgmsg(filtered_image, "bgr8")
            filtered_msg.header = msg.header
            self.filtered_image_publisher.publish(filtered_msg)
            
            # Log detection stats
            stable_count = sum(1 for t in self.tracked_circles if t['confidence'] >= self.CONFIDENCE_THRESHOLD)
            if stable_count > 0:
                self.get_logger().info(f'Frame {self.frame_count}: {stable_count} stable balls detected')
                
        except Exception as e:
            self.get_logger().error(f'Error processing image: {str(e)}')

def main(args=None):
    rclpy.init(args=args)
    
    ball_finder_node = BallFinderNode()
    
    try:
        rclpy.spin(ball_finder_node)
    except KeyboardInterrupt:
        pass
    finally:
        ball_finder_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()