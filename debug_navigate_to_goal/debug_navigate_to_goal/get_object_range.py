import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan, PointCloud2
import laser_geometry.laser_geometry as lg
import tf2_ros
import tf2_sensor_msgs.tf2_sensor_msgs as tf2_sm
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy, QoSHistoryPolicy
import rclpy.duration


class ScanToPointcloud(Node):
    def __init__(self):
        super().__init__('scan_to_pointcloud')
        self.laser_projector = lg.LaserProjection()
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        custom_qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1
        )

        self.create_subscription(LaserScan, '/scan', self.scan_callback, custom_qos_profile)
        self.publisher = self.create_publisher(PointCloud2, '/scan_points_odom', 10)

    def scan_callback(self, scan_msg):
        # Convert LaserScan → PointCloud2 (in the scan frame)
        cloud_in_scan_frame = self.laser_projector.projectLaser(scan_msg)

        try:
            # Wait for the transform to become available with a timeout
            # This is important for static transforms which may take time to be published
            if self.tf_buffer.can_transform('odom', scan_msg.header.frame_id, rclpy.time.Time(), timeout=rclpy.duration.Duration(seconds=1.0)):
                # Lookup the transform from base_scan → odom
                transform = self.tf_buffer.lookup_transform(
                    'odom',
                    scan_msg.header.frame_id,  # usually 'base_scan'
                    rclpy.time.Time(),
                    timeout=rclpy.duration.Duration(seconds=1.0)
                )

                # Transform the cloud to odom frame
                cloud_in_odom = tf2_sm.do_transform_cloud(cloud_in_scan_frame, transform)

                # Publish the result
                self.publisher.publish(cloud_in_odom)
            else:
                self.get_logger().warn(f'Transform from {scan_msg.header.frame_id} to odom not available')

        except Exception as e:
            self.get_logger().warn(f'Could not transform: {e}')

def main():
    rclpy.init()
    node = ScanToPointcloud()
    rclpy.spin(node)

if __name__ == '__main__':
    main()
