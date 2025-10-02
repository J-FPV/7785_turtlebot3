#!/usr/bin/env python3

# Authors: Shaoyu Zeng, Shanyu Jiang

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Float32
import cv2
from cv_bridge import CvBridge
import numpy as np
import math

from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy, QoSHistoryPolicy

class DetectObjectNode(Node):
    def __init__(self):
        super().__init__('detect_object_node')
        
        self.bridge = CvBridge()
        
        custom_qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1
        )

        self.image_subscription = self.create_subscription(
            CompressedImage,
            '/image_raw/compressed',
            self.image_callback,
            custom_qos_profile
        )
        
        self.bearing_publisher = self.create_publisher(
            Float32,
            '/object/bearing',
            custom_qos_profile
        )
        
        # Camera parameters
        self.image_width = 320
        self.image_height = 240
        self.horizontal_fov = math.radians(62.2)
        
        # Detection parameters
        self.tracking_circles = []
        self.next_id = 0
        self.frame_count = 0
        
        # Tracking parameters
        self.CONFIDENCE_THRESHOLD = 5
        self.MAX_CONFIDENCE = 15
        self.CONFIDENCE_INCREASE = 1.0
        self.CONFIDENCE_DECREASE = 1.5
        self.DISTANCE_THRESHOLD = 50
        self.RADIUS_THRESHOLD = 30
        
        self.get_logger().info('Detect Object Node initialized')

    def calculate_matching_error(self, circle1, circle2):
        """Calculate matching error between two circles"""
        x1, y1, r1 = circle1
        x2, y2, r2 = circle2
        center_distance = math.sqrt((x1 - x2)**2 + (y1 - y2)**2)
        radius_diff = abs(r1 - r2)
        return center_distance + radius_diff

    def update_tracking(self, new_circles):
        """Update tracking of detected circles"""
        self.frame_count += 1
        if new_circles is None:
            new_circles = []
        
        matched_tracks = set()
        matched_detections = set()
        
        # Match new detections to existing tracked circles
        for i, new_circle in enumerate(new_circles):
            best_match = None
            best_error = float('inf')
            
            for j, tracked in enumerate(self.tracking_circles):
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
                self.tracking_circles[best_match]['circle'] = new_circle
                self.tracking_circles[best_match]['confidence'] = min(
                    self.tracking_circles[best_match]['confidence'] + self.CONFIDENCE_INCREASE,
                    self.MAX_CONFIDENCE
                )
                matched_tracks.add(best_match)
                matched_detections.add(i)
        
        # Add new tracks for unmatched detections
        for i, new_circle in enumerate(new_circles):
            if i not in matched_detections:
                self.tracking_circles.append({
                    'id': self.next_id,
                    'circle': new_circle,
                    'confidence': self.CONFIDENCE_INCREASE
                })
                self.next_id += 1
        
        # Decrease confidence for unmatched tracks
        for i, tracked in enumerate(self.tracking_circles):
            if i not in matched_tracks:
                self.tracking_circles[i]['confidence'] -= self.CONFIDENCE_DECREASE
        
        # Remove tracks with low confidence
        self.tracking_circles = [t for t in self.tracking_circles if t['confidence'] > -3]

    def detect_objects(self, frame):
        """Detect objects (blue balls) in the frame"""
        # Update image dimensions
        self.image_height, self.image_width = frame.shape[:2]
        
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Define color range (HSV) for blue objects
        lower_blue = np.array([90, 50, 50])
        upper_blue = np.array([140, 255, 255])
        
        # Create and apply mask for blue color
        mask = cv2.inRange(hsv, lower_blue, upper_blue)
        filtered = cv2.bitwise_and(frame, frame, mask=mask)

        # Convert to grayscale and apply Gaussian blur
        gray = cv2.cvtColor(filtered, cv2.COLOR_BGR2GRAY)
        smoothed = cv2.GaussianBlur(gray, (9, 9), 2)
        
        # Detect circles using HoughCircles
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
        
        return detected_circles

    def pixel_to_bearing(self, pixel_x):
        """Convert pixel x coordinate to bearing angle in radians"""
        # Positive angle means object is to the left of center
        # Negative angle means object is to the right of center
        bearing_angle = -(pixel_x - (self.image_width / 2)) * self.horizontal_fov / self.image_width
        return bearing_angle

    def publish_bearing(self):
        """Publish bearing of the most confident detected object"""
        # Find the most confident tracked object
        best_track = None
        best_confidence = 0
        
        for tracked in self.tracking_circles:
            if (tracked['confidence'] >= self.CONFIDENCE_THRESHOLD and 
                tracked['confidence'] > best_confidence):
                best_confidence = tracked['confidence']
                best_track = tracked
        
        if best_track is not None:
            x, y, r = best_track['circle']
            bearing = self.pixel_to_bearing(x)
            bearing_msg = Float32()
            bearing_msg.data = bearing
            self.bearing_publisher.publish(bearing_msg)
            
            self.get_logger().info(f'Published bearing: {bearing:.3f} rad ({math.degrees(bearing):.1f} deg) for object at pixel ({x}, {y})')

    def image_callback(self, msg):
        """Process incoming image and detect objects"""
        try:
            cv_image = self.bridge.compressed_imgmsg_to_cv2(msg, "bgr8")
            detected_circles = self.detect_objects(cv_image)
            self.publish_bearing()
            
            # Log detection stats
            stable_count = sum(1 for t in self.tracking_circles if t['confidence'] >= self.CONFIDENCE_THRESHOLD)
            if stable_count > 0:
                self.get_logger().info(f'Frame {self.frame_count}: {stable_count} stable objects detected')
                
        except Exception as e:
            self.get_logger().error(f'Error processing image: {str(e)}')

def main(args=None):
    rclpy.init(args=args)
    
    detect_object_node = DetectObjectNode()
    
    try:
        rclpy.spin(detect_object_node)
    except KeyboardInterrupt:
        pass
    finally:
        detect_object_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()