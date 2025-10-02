#!/usr/bin/env python3

# Authors: Shaoyu Zeng, Shanyu Jiang

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image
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
        self.CONFIDENCE_DECREASE = 1.0
        self.DISTANCE_THRESHOLD = 50
        self.RADIUS_THRESHOLD = 30
        
        self.get_logger().info('Detect Object Node initialized')

    def __del__(self):
        """Cleanup OpenCV windows when node is destroyed"""
        cv2.destroyAllWindows()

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
        lower_blue = np.array([80, 30, 30])
        upper_blue = np.array([150, 255, 255])


        lower_blue = np.array([25, 80, 0])
        upper_blue = np.array([150, 255, 255])
    
        # Create and apply mask for blue color
        mask = cv2.inRange(hsv, lower_blue, upper_blue)
        filtered = cv2.bitwise_and(frame, frame, mask=mask)

        # Visualize HSV filtered images in OpenCV windows
        # cv2.imshow('Original Frame', frame)
        cv2.imshow('HSV', hsv)
        cv2.imshow('HSV Filtered', filtered)
        cv2.waitKey(1)  # Non-blocking wait for key press

        # Convert to grayscale and apply Gaussian blur
        gray = cv2.cvtColor(filtered, cv2.COLOR_BGR2GRAY)
        smoothed = cv2.GaussianBlur(gray, (9, 9), 2)
        
        # Visualize preprocessing steps
        # cv2.imshow('Smoothed (Pre-HoughCircles)', smoothed)
        
        # Detect circles using HoughCircles
        # Lowered thresholds for more sensitive detection
        circles = cv2.HoughCircles(
            smoothed,
            cv2.HOUGH_GRADIENT,
            dp=0.8,        # Slightly higher for faster processing
            minDist=40,    # Reduced to allow closer circles
            param1=50,     # LOWERED: More sensitive edge detection
            param2=25,     # LOWERED: More permissive circle detection
            minRadius=10,  # Set minimum size to avoid tiny false positives
            maxRadius=200,
        )
        
        detected_circles = []
        # Create visualization of HoughCircles detection
        hough_visualization = cv2.cvtColor(smoothed, cv2.COLOR_GRAY2BGR)
        
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            detected_circles = [(x, y, r) for x, y, r in circles]
            
            # Draw detected circles on visualization
            for x, y, r in circles:
                # Draw circle outline
                cv2.circle(hough_visualization, (x, y), r, (0, 255, 0), 2)
                # Draw center point
                cv2.circle(hough_visualization, (x, y), 3, (0, 0, 255), -1)
                # Add radius text
                cv2.putText(hough_visualization, f'r={r}', (x - 10, y - r - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        
        # Show HoughCircles detection result
        cv2.imshow('HoughCircles Detection', hough_visualization)
        
        self.update_tracking(detected_circles)
        
        return detected_circles

    def pixel_to_bearing(self, pixel_x):
        """Convert pixel x coordinate to bearing angle in radians"""
        # Positive angle means object is to the left of center
        # Negative angle means object is to the right of center
        bearing_angle = -(pixel_x - (self.image_width / 2)) * self.horizontal_fov / self.image_width
        return bearing_angle

    def publish_bearing(self):
        """Publish bearing of the most confident detected object, or 0 if none"""
        # Find the most confident tracked object
        best_track = None
        best_confidence = 0
        
        for tracked in self.tracking_circles:
            if (tracked['confidence'] >= self.CONFIDENCE_THRESHOLD and 
                tracked['confidence'] > best_confidence):
                best_confidence = tracked['confidence']
                best_track = tracked
        
        bearing_msg = Float32()
        
        if best_track is not None:
            x, y, r = best_track['circle']
            bearing = self.pixel_to_bearing(x)
            bearing_msg.data = bearing
            self.get_logger().info(f'Published bearing: {bearing:.3f} rad ({math.degrees(bearing):.1f} deg) for object at pixel ({x}, {y})')
        else:
            # No object detected - publish 0
            bearing_msg.data = 0.0
            self.get_logger().debug('No confident object detected - published bearing: 0.0')
        
        self.bearing_publisher.publish(bearing_msg)

    def show_debug_image(self, original_frame):
        """Show debug visualization image with detected circles in CV2 window"""
        debug_frame = original_frame.copy()
        
        # Draw all tracked circles
        for tracked in self.tracking_circles:
            x, y, r = tracked['circle']
            confidence = tracked['confidence']
            
            # Choose color based on confidence
            if confidence >= self.CONFIDENCE_THRESHOLD:
                # Green for confident detections
                color = (0, 255, 0)
                thickness = 3
            else:
                # Yellow for low confidence detections
                color = (0, 255, 255)
                thickness = 2
            
            # Draw circle
            cv2.circle(debug_frame, (int(x), int(y)), int(r), color, thickness)
            
            # Draw center point
            cv2.circle(debug_frame, (int(x), int(y)), 3, color, -1)
            
            # Add text with ID and confidence
            text = f"ID:{tracked['id']} C:{confidence:.1f}"
            cv2.putText(debug_frame, text, (int(x) - 30, int(y) - r - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Draw center line for bearing reference
        center_x = self.image_width // 2
        cv2.line(debug_frame, (center_x, 0), (center_x, self.image_height), (255, 0, 0), 1)
        
        # Add frame info
        info_text = f"Frame: {self.frame_count}, Tracked: {len(self.tracking_circles)}"
        cv2.putText(debug_frame, info_text, (10, 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Display debug image in CV2 window
        cv2.imshow('Debug - Tracked Objects', debug_frame)

    def image_callback(self, msg):
        """Process incoming image and detect objects"""
        try:
            cv_image = self.bridge.compressed_imgmsg_to_cv2(msg, "bgr8")
            detected_circles = self.detect_objects(cv_image)
            self.publish_bearing()
            self.show_debug_image(cv_image)
            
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
        cv2.destroyAllWindows()  # Cleanup OpenCV windows
        detect_object_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()