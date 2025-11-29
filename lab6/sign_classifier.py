#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image as PILImage
import numpy as np
import json
import os

class SignClassifier(Node):
    def __init__(self, model_path, class_names=None):
        super().__init__('sign_classifier')
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._load_model(model_path)
        self.class_names = class_names or [f"Class_{i}" for i in range(6)]
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        self.bridge = CvBridge()
        
        self.result_publisher = self.create_publisher(String, '/sign_classification', 10)
        # human readable publisher: publishes the recognized sign name and confidence
        self.human_pub = self.create_publisher(String, '/sign_classification/human', 10)
        
        image_topic = '/simulated_camera/image_raw'
        # image_topic = '/camera/image_raw'
        self._video_subscriber = self.create_subscription(
            Image,
            image_topic,
            self._image_callback,
            1)
        self._video_subscriber
        
        self.timer = self.create_timer(0.1, self.publish_results)  # 10Hz
        self.latest_result = None
        self._last_published = None
    
    def _load_model(self, model_path):
        checkpoint = torch.load(model_path, map_location=self.device)
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, checkpoint['num_classes'])
        model.load_state_dict(checkpoint['state_dict'])
        model = model.to(self.device)
        model.eval()
        return model
    
    def _image_callback(self, image_msg):
        try:
            self._imgRGB = self.bridge.imgmsg_to_cv2(image_msg, "rgb8")
            pil_image = PILImage.fromarray(self._imgRGB)
            input_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(input_tensor)
                probabilities = torch.softmax(outputs, dim=1)
                pred_class = outputs.argmax(1).item()
                confidence = probabilities[0][pred_class].item()
            self.latest_result = {
                'class_id': pred_class,
                'class_name': self.class_names[pred_class] if pred_class < len(self.class_names) else f"Class_{pred_class}",
                'confidence': confidence
            }
            
        except Exception as e:
            self.get_logger().error(f"Error in image callback: {str(e)}")
    
    def publish_results(self):
        if self.latest_result:
            # Publish original (machine-readable) JSON
            msg = String()
            msg.data = json.dumps(self.latest_result)
            self.result_publisher.publish(msg)

            # Prepare human readable message
            name = self.latest_result.get('class_name', 'Unknown')
            conf = self.latest_result.get('confidence', 0.0)
            human_text = f"Recognized sign: {name} (confidence: {conf:.2f})"

            # Print to console and ROS logger
            print(human_text)
            self.get_logger().info(human_text)

            # Publish human readable string when it changes
            if self._last_published != human_text:
                human_msg = String()
                human_msg.data = human_text
                self.human_pub.publish(human_msg)
                self._last_published = human_text
    

def main(args=None):
    rclpy.init(args=args)
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, "resnet50_signs.pt")
    class_names = ["Wall", "Left", "Right", "TurnAround", "Stop", "Goal"]
    
    classifier = SignClassifier(model_path, class_names)
    
    try:
        rclpy.spin(classifier)
    except KeyboardInterrupt:
        pass
    finally:
        classifier.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()