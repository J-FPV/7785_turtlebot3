import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan, PointCloud2
from geometry_msgs.msg import PolygonStamped, Point32, Point
from visualization_msgs.msg import Marker, MarkerArray
from sensor_msgs_py import point_cloud2 as pc2
import numpy as np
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
        self.polygon_pub = self.create_publisher(PolygonStamped, '/object_polygons', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/object_polygon_markers', 10)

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

                # Extract points from the PointCloud2 in odom frame
                points_gen = pc2.read_points(cloud_in_odom, field_names=("x", "y", "z"), skip_nans=True)
                pts = np.array(list(points_gen), dtype=np.float32)

                if pts.size == 0:
                    return

                # Keep only x,y (2D clustering on ground plane)
                xy = pts[:, :2]

                # Cluster using a simple DBSCAN-like algorithm (no external deps)
                clusters = self._dbscan(xy, eps=0.2, min_samples=3)

                # Build MarkerArray and publish polygons (PolygonStamped per cluster)
                marker_array = MarkerArray()
                marker_id = 0
                for cid, inds in enumerate(clusters):
                    if len(inds) == 0:
                        continue
                    cluster_pts = xy[inds]
                    if cluster_pts.shape[0] < 3:
                        continue

                    # Compute 2D convex hull (returns points in CCW order)
                    hull = self._convex_hull(cluster_pts)

                    # Create PolygonStamped message (vertices in odom/world frame)
                    poly = PolygonStamped()
                    poly.header.stamp = scan_msg.header.stamp
                    poly.header.frame_id = 'odom'
                    poly.polygon.points = [Point32(x=float(p[0]), y=float(p[1]), z=0.0) for p in hull]
                    self.polygon_pub.publish(poly)

                    # Also create a Marker for RViz visualization (LINE_STRIP closed)
                    marker = Marker()
                    marker.header = poly.header
                    marker.ns = 'object_hulls'
                    marker.id = marker_id
                    marker.type = Marker.LINE_STRIP
                    marker.action = Marker.ADD
                    marker.scale.x = 0.03
                    marker.color.r = 0.0
                    marker.color.g = 1.0
                    marker.color.b = 0.0
                    marker.color.a = 1.0
                    # convert to geometry_msgs/Point and close the loop
                    pts_list = [Point(x=float(p[0]), y=float(p[1]), z=0.0) for p in hull]
                    if len(pts_list) > 0:
                        pts_list.append(pts_list[0])
                    marker.points = pts_list
                    marker_array.markers.append(marker)
                    marker_id += 1

                if len(marker_array.markers) > 0:
                    self.marker_pub.publish(marker_array)
            else:
                self.get_logger().warn(f'Transform from {scan_msg.header.frame_id} to odom not available')

        except Exception as e:
            self.get_logger().warn(f'Could not transform: {e}')

    def _dbscan(self, points, eps=0.2, min_samples=3):
        """A simple DBSCAN implementation returning a list of index arrays for each cluster."""
        if points.shape[0] == 0:
            return []

        N = points.shape[0]
        # Precompute distance matrix (squared)
        diff = points[:, None, :] - points[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        eps2 = eps * eps

        visited = np.zeros(N, dtype=bool)
        labels = -1 * np.ones(N, dtype=int)
        cluster_id = 0

        for i in range(N):
            if visited[i]:
                continue
            visited[i] = True
            neighbors = np.where(dist2[i] <= eps2)[0]
            if neighbors.size < min_samples:
                labels[i] = -1  # noise for now
                continue

            # create new cluster
            labels[neighbors] = cluster_id
            seeds = list(neighbors)
            while seeds:
                current = seeds.pop()
                if not visited[current]:
                    visited[current] = True
                    cur_neighbors = np.where(dist2[current] <= eps2)[0]
                    if cur_neighbors.size >= min_samples:
                        for nb in cur_neighbors:
                            if labels[nb] == -1:
                                labels[nb] = cluster_id
                            if not visited[nb]:
                                seeds.append(nb)
                if labels[current] == -1:
                    labels[current] = cluster_id

            cluster_id += 1

        clusters = []
        for cid in range(cluster_id):
            clusters.append(np.where(labels == cid)[0])
        return clusters

    def _convex_hull(self, points):
        """Andrew monotone chain convex hull. Input: (N,2) array. Returns list of points in CCW order."""
        pts = np.asarray(points)
        # Remove duplicates
        pts = np.unique(pts, axis=0)
        if pts.shape[0] <= 1:
            return pts.tolist()

        # Sort by x, then y
        idx = np.lexsort((pts[:, 1], pts[:, 0]))
        pts = pts[idx]

        def cross(o, a, b):
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

        lower = []
        for p in pts:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
                lower.pop()
            lower.append(tuple(p))

        upper = []
        for p in pts[::-1]:
            while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
                upper.pop()
            upper.append(tuple(p))

        # Concatenate lower and upper to get full hull; omit last point of each because it repeats
        full = lower[:-1] + upper[:-1]
        return [np.array(p) for p in full]

def main():
    rclpy.init()
    node = ScanToPointcloud()
    rclpy.spin(node)

if __name__ == '__main__':
    main()
