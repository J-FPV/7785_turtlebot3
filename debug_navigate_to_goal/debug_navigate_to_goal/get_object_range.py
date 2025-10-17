import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import PointStamped, Point, PolygonStamped, Point32
from visualization_msgs.msg import Marker, MarkerArray
from nav_msgs.msg import Odometry
import numpy as np
import math
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy, QoSHistoryPolicy


class ScanToPointcloud(Node):
    def __init__(self):
        super().__init__('scan_to_pointcloud')

        custom_qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1
        )

        self.create_subscription(LaserScan, '/scan', self.scan_callback, custom_qos_profile)
        self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        
        self.marker_pub = self.create_publisher(MarkerArray, '/object_clusters', 10)
        self.polygon_pub = self.create_publisher(PolygonStamped, '/nearest_object_polygon', 10)
        
        # Robot pose in global frame (relative odometry)
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_yaw = 0.0
        
        # Relative odometry variables
        self.Init = True
        self.Init_ang = 0.0
        self.Init_pos = Point()
        self.globalPos = Point()
        self.globalAng = 0.0
        self.current_position = [0.0, 0.0]
        self.current_yaw = 0.0

    def odom_callback(self, msg):
        self.update_Odometry(msg)
        self.current_position[0] = self.globalPos.x
        self.current_position[1] = self.globalPos.y
        self.current_yaw = self.globalAng
        
        # Update robot pose for compatibility with existing code
        self.robot_x = self.globalPos.x
        self.robot_y = self.globalPos.y
        self.robot_yaw = self.globalAng

    def update_Odometry(self, Odom):
        position = Odom.pose.pose.position
        q = Odom.pose.pose.orientation
        orientation = np.arctan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        
        if self.Init:
            self.Init = False
            self.Init_ang = orientation
            self.globalAng = self.Init_ang
            Mrot = np.matrix([[np.cos(self.Init_ang), np.sin(self.Init_ang)],
                             [-np.sin(self.Init_ang), np.cos(self.Init_ang)]])
            self.Init_pos.x = Mrot.item((0,0))*position.x + Mrot.item((0,1))*position.y
            self.Init_pos.y = Mrot.item((1,0))*position.x + Mrot.item((1,1))*position.y
            self.Init_pos.z = position.z
        
        Mrot = np.matrix([[np.cos(self.Init_ang), np.sin(self.Init_ang)],
                         [-np.sin(self.Init_ang), np.cos(self.Init_ang)]])
        self.globalPos.x = Mrot.item((0,0))*position.x + Mrot.item((0,1))*position.y - self.Init_pos.x
        self.globalPos.y = Mrot.item((1,0))*position.x + Mrot.item((1,1))*position.y - self.Init_pos.y
        self.globalAng = orientation - self.Init_ang

    def scan_callback(self, scan_msg):
        points_robot = self.laser_to_points(scan_msg)
        if len(points_robot) == 0:
            return
        clusters = self.simple_cluster(points_robot, max_distance=0.3)
        
        if len(clusters) > 0:
            nearest_cluster = self.find_nearest_cluster_robot_frame(clusters)
            hull = self.convex_hull(nearest_cluster)
            self.publish_polygon(hull, scan_msg.header)
        
        self.visualize_clusters(clusters, scan_msg.header)

    def laser_to_points(self, scan_msg):
        """Convert LaserScan to 2D points in robot frame"""
        points = []
        angle = scan_msg.angle_min
        max_range = 1.0
        
        for i, range_val in enumerate(scan_msg.ranges):
            if scan_msg.range_min <= range_val <= min(scan_msg.range_max, max_range):
                x = range_val * math.cos(angle)
                y = range_val * math.sin(angle)
                points.append([x, y])
            angle += scan_msg.angle_increment
            
        return np.array(points)

    def transform_to_global(self, points_robot):
        """Transform points from robot frame to global frame"""
        if len(points_robot) == 0:
            return np.array([])
            
        points_global = []
        cos_yaw = math.cos(self.robot_yaw)
        sin_yaw = math.sin(self.robot_yaw)
        
        for point in points_robot:
            x_robot, y_robot = point
            # Rotation + translation
            x_global = cos_yaw * x_robot - sin_yaw * y_robot + self.robot_x
            y_global = sin_yaw * x_robot + cos_yaw * y_robot + self.robot_y
            points_global.append([x_global, y_global])
            
        return np.array(points_global)

    def find_nearest_cluster_robot_frame(self, clusters):
        min_distance = float('inf')
        nearest_cluster = None
        for cluster in clusters:
            distances = []
            for point in cluster:
                dist = math.sqrt(point[0]**2 + point[1]**2)
                distances.append(dist)
            avg_distance = sum(distances) / len(distances)
            if avg_distance < min_distance:
                min_distance = avg_distance
                nearest_cluster = cluster
        return nearest_cluster

    def convex_hull(self, points):
        """Compute convex hull using Graham scan algorithm"""
        if len(points) < 3:
            return points
            
        points = np.array(points)
        
        # Find bottom-most point (and leftmost in case of tie)
        start_idx = np.lexsort((points[:, 0], points[:, 1]))[0]
        start_point = points[start_idx]
        
        # Sort points by polar angle with respect to start point
        def polar_angle(p):
            dx = p[0] - start_point[0]
            dy = p[1] - start_point[1]
            return math.atan2(dy, dx)
        
        # Remove start point and sort others by polar angle
        other_points = np.delete(points, start_idx, axis=0)
        sorted_points = sorted(other_points, key=polar_angle)
        
        # Graham scan
        hull = [start_point]
        
        for point in sorted_points:
            # Remove points that make clockwise turn
            while len(hull) > 1:
                # Cross product to check turn direction
                v1 = hull[-1] - hull[-2]
                v2 = point - hull[-1]
                cross = v1[0] * v2[1] - v1[1] * v2[0]
                if cross > 0:  # Counter-clockwise turn
                    break
                hull.pop()
            hull.append(point)
            
        return hull

    def publish_polygon(self, hull, header):
        if len(hull) < 3:
            return
        poly = PolygonStamped()
        poly.header.stamp = header.stamp
        poly.header.frame_id = header.frame_id
        for point in hull:
            p32 = Point32()
            p32.x = float(point[0])
            p32.y = float(point[1])
            p32.z = 0.0
            poly.polygon.points.append(p32)
        self.polygon_pub.publish(poly)

    def simple_cluster(self, points, max_distance=0.3):
        """Simple clustering based on distance threshold"""
        if len(points) == 0:
            return []
            
        clusters = []
        used = np.zeros(len(points), dtype=bool)
        
        for i in range(len(points)):
            if used[i]:
                continue
                
            cluster = [i]
            used[i] = True
            
            # Find nearby points
            for j in range(i + 1, len(points)):
                if used[j]:
                    continue
                    
                # Check distance to any point in current cluster
                min_dist = float('inf')
                for k in cluster:
                    dist = np.linalg.norm(points[j] - points[k])
                    min_dist = min(min_dist, dist)
                    
                if min_dist <= max_distance:
                    cluster.append(j)
                    used[j] = True
            
            # Only keep clusters with minimum points
            if len(cluster) >= 3:
                clusters.append([points[idx] for idx in cluster])
                
        return clusters

    def visualize_clusters(self, clusters, header):
        marker_array = MarkerArray()
        
        for i, cluster in enumerate(clusters):
            marker = Marker()
            marker.header = header
            marker.ns = 'clusters'
            marker.id = i
            marker.type = Marker.SPHERE_LIST
            marker.action = Marker.ADD
            marker.scale.x = 0.1
            marker.scale.y = 0.1
            marker.scale.z = 0.1
            marker.color.r = 1.0
            marker.color.g = 0.0
            marker.color.b = 0.0
            marker.color.a = 1.0
            
            for point in cluster:
                p = Point()
                p.x = float(point[0])
                p.y = float(point[1])
                p.z = 0.0
                marker.points.append(p)
                
            marker_array.markers.append(marker)
        
        # Clear old markers
        for i in range(len(clusters), 50):
            marker = Marker()
            marker.header = header
            marker.ns = 'clusters'
            marker.id = i
            marker.action = Marker.DELETE
            marker_array.markers.append(marker)
            
        self.marker_pub.publish(marker_array)

def main():
    rclpy.init()
    node = ScanToPointcloud()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__ == '__main__':
    main()
