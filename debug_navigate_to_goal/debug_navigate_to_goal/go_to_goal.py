#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist, Point, PolygonStamped
from visualization_msgs.msg import Marker
import math
import numpy as np

class GoToGoalNode(Node):
    def __init__(self):
        super().__init__('go_to_goal_node')
        
        self.odom_subscription = self.create_subscription(
            Odometry,
            '/odom',
            self.odom_callback,
            1
        )
        
        self.cmd_vel_publisher = self.create_publisher(
            Twist,
            '/cmd_vel',
            10
        )

        # Marker publishers for nearest point and nearest edge (in robot frame: base_scan)
        self.point_marker_publisher = self.create_publisher(
            Marker,
            '/nearest_point_marker',
            10
        )

        self.edge_marker_publisher = self.create_publisher(
            Marker,
            '/nearest_edge_marker',
            10
        )
        
        self.polygon_subscription = self.create_subscription(
            PolygonStamped,
            '/nearest_object_polygon',
            self.polygon_callback,
            10
        )
        
        self.waypoints = [
            [1.5, 0.0],
            [1.5, 1.4],
            [0.0, 1.4]
        ]
        
        self.current_waypoint_index = 0
        self.current_position = [0.0, 0.0]
        self.current_yaw = 0.0
        self.threshold = 0.03
        self.task_completed = False

        # Relative odometry variables
        self.Init = True
        self.Init_ang = 0.0
        self.Init_pos = Point()
        self.globalPos = Point()
        self.globalAng = 0.0

        # Obstacle information
        self.obstacle_polygon = None
        self.nearest_edge = None
        self.nearest_point = None
        self.obstacle_distance = float('inf')

        # State transition parameters
        self.safety_distance = 0.22
        self.epsilon = 0.08
        self.state = "GoToGoal"
        self.follow_wall_direction = None

        # Control parameters
        self.kp_linear = 1.0
        self.kp_angular = 2.0
        self.timer = self.create_timer(0.2, self.control_loop)
        
        self.get_logger().info('Go to Goal Node initialized')

    def odom_callback(self, msg):
        self.update_Odometry(msg)
        self.current_position[0] = self.globalPos.x
        self.current_position[1] = self.globalPos.y
        self.current_yaw = self.globalAng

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

    def polygon_callback(self, msg):
        self.obstacle_polygon = msg

    def create_point_marker(self, point, marker_id=0):
        m = Marker()
        m.header.frame_id = 'base_scan'
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = 'nearest_point'
        m.id = marker_id
        m.type = Marker.SPHERE
        m.action = Marker.ADD
        m.pose.position.x = float(point[0])
        m.pose.position.y = float(point[1])
        m.pose.position.z = 0.0
        m.pose.orientation.w = 1.0
        m.scale.x = 0.06
        m.scale.y = 0.06
        m.scale.z = 0.06
        m.color.r = 1.0
        m.color.g = 0.0
        m.color.b = 0.0
        m.color.a = 1.0
        return m

    def create_edge_marker(self, a, b, marker_id=1):
        m = Marker()
        m.header.frame_id = 'base_scan'
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = 'nearest_edge'
        m.id = marker_id
        m.type = Marker.LINE_STRIP
        m.action = Marker.ADD
        # two points for the segment
        p1 = Point()
        p1.x = float(a[0])
        p1.y = float(a[1])
        p1.z = 0.0
        p2 = Point()
        p2.x = float(b[0])
        p2.y = float(b[1])
        p2.z = 0.0
        m.points.append(p1)
        m.points.append(p2)
        m.scale.x = 0.04  # line width
        m.color.r = 0.0
        m.color.g = 1.0
        m.color.b = 0.0
        m.color.a = 1.0
        return m

    def publish_markers(self):
        # Publish or delete markers depending on obstacle presence
        if self.nearest_point is None or self.nearest_edge is None:
            # delete markers
            del_point = Marker()
            del_point.header.frame_id = 'base_scan'
            del_point.header.stamp = self.get_clock().now().to_msg()
            del_point.ns = 'nearest_point'
            del_point.id = 0
            del_point.action = Marker.DELETE
            self.point_marker_publisher.publish(del_point)

            del_edge = Marker()
            del_edge.header.frame_id = 'base_scan'
            del_edge.header.stamp = self.get_clock().now().to_msg()
            del_edge.ns = 'nearest_edge'
            del_edge.id = 1
            del_edge.action = Marker.DELETE
            self.edge_marker_publisher.publish(del_edge)
            return

        # nearest_point is numpy array, nearest_edge is tuple (A,B)
        try:
            pt = self.nearest_point
            self.point_marker_publisher.publish(self.create_point_marker(pt, marker_id=0))
            A, B = self.nearest_edge
            self.edge_marker_publisher.publish(self.create_edge_marker(A, B, marker_id=1))
        except Exception as e:
            # Safe-guard: delete markers on error
            self.get_logger().warn(f'Failed to publish markers: {e}')
            del_point = Marker()
            del_point.header.frame_id = 'base_scan'
            del_point.header.stamp = self.get_clock().now().to_msg()
            del_point.ns = 'nearest_point'
            del_point.id = 0
            del_point.action = Marker.DELETE
            self.point_marker_publisher.publish(del_point)
            del_edge = Marker()
            del_edge.header.frame_id = 'base_scan'
            del_edge.header.stamp = self.get_clock().now().to_msg()
            del_edge.ns = 'nearest_edge'
            del_edge.id = 1
            del_edge.action = Marker.DELETE
            self.edge_marker_publisher.publish(del_edge)

    def point_equal(self, p1, p2):
        return np.linalg.norm(p1 - p2) < 1e-4

    def process_obstacle_polygon(self):
        if self.obstacle_polygon is None or len(self.obstacle_polygon.polygon.points) < 3:
            self.nearest_edge = None
            self.nearest_point = None
            self.obstacle_distance = float('inf')
            return

        polygon_points = self.obstacle_polygon.polygon.points
        robot_pos = np.array([0.0, 0.0])
        
        min_distance = float('inf')
        nearest_edge = None
        nearest_point = None

        for i in range(len(polygon_points)):
            j = (i + 1) % len(polygon_points)
            p1 = np.array([polygon_points[i].x, polygon_points[i].y])
            p2 = np.array([polygon_points[j].x, polygon_points[j].y])
            closest_point = self.closest_point_to_origin(p1, p2)
            distance = np.linalg.norm(closest_point - robot_pos)
            
            if distance < min_distance:
                min_distance = distance
                nearest_edge = (p1, p2)
                nearest_point = closest_point

        self.nearest_edge = nearest_edge
        self.nearest_point = nearest_point
        self.obstacle_distance = min_distance
        if self.point_equal(nearest_edge[0], nearest_point) or self.point_equal(nearest_edge[1], nearest_point):
            # Nearest point is a corner, find the vertex index in polygon_points
            for i in range(len(polygon_points)):
                if self.point_equal(np.array([polygon_points[i].x, polygon_points[i].y]), nearest_point):
                    self.nearest_corner_index = i
                    break
            # Synthesize an edge based on this corner
            prev_index = (self.nearest_corner_index - 1) % len(polygon_points)
            next_index = (self.nearest_corner_index + 1) % len(polygon_points)
            p_prev = np.array([polygon_points[prev_index].x, polygon_points[prev_index].y])
            p_next = np.array([polygon_points[next_index].x, polygon_points[next_index].y])
            new_dir = p_next - p_prev
            new_dir = new_dir / (np.linalg.norm(new_dir) + 1e-6)
            p1 = nearest_point + new_dir * 0.5
            p2 = nearest_point - new_dir * 0.5
            self.nearest_edge = (p1, p2)
            
    def closest_point_to_origin(self, A, B):
        A = np.array(A)
        B = np.array(B)
        AB = B - A
        t = -np.dot(A, AB) / np.dot(AB, AB)
        t = max(0, min(1, t))
        P = A + t * AB
        return P

    def get_waypoint(self):
        if self.current_waypoint_index >= len(self.waypoints):
            self.task_completed = True
            return
        
        goal = self.waypoints[self.current_waypoint_index]
        dx = goal[0] - self.current_position[0]
        dy = goal[1] - self.current_position[1]
        distance = math.sqrt(dx*dx + dy*dy)
        if distance < self.threshold:
            self.current_waypoint_index += 1
            self.get_logger().info(f'Waypoint {self.current_waypoint_index} reached')
            if self.current_waypoint_index >= len(self.waypoints):
                self.task_completed = True
                self.get_logger().info('All waypoints reached')

    def get_state(self):
        # GoToGoal, AvoidObstacle, FWCW, FWCCW
        if self.nearest_point is None:
            return "GoToGoal"
        if self.state == "GoToGoal":
            if self.obstacle_distance < self.safety_distance:
                dx, dy = self.get_goal_vector()
                fwcw_vector, fwccw_vector = self.get_wall_follow_vector().values()
                # Transform to global frame and compare the direction
                cos_yaw = math.cos(self.current_yaw)
                sin_yaw = math.sin(self.current_yaw)
                fwcw_global = np.array([
                    cos_yaw * fwcw_vector[0] - sin_yaw * fwcw_vector[1],
                    sin_yaw * fwcw_vector[0] + cos_yaw * fwcw_vector[1]
                ])
                if (dx * fwcw_global[0] + dy * fwcw_global[1]) > 0:
                    self.get_logger().info(f'Switching from {self.state} to FWCW, fwcw_global: {fwcw_global}, goal_vector: {[dx, dy]}')
                    return "FWCW"
                else:
                    self.get_logger().info(f'Switching from {self.state} to FWCCW, fwccw_global: {-fwcw_global}, goal_vector: {[dx, dy]}')
                    return "FWCCW"
            return "GoToGoal"
                
        elif self.state in ["FWCW", "FWCCW"]:
            self.follow_wall_direction = self.state
            if self.obstacle_distance >= self.safety_distance + self.epsilon:
                self.get_logger().info(f'Switching from {self.state} to GoToGoal')
                return "GoToGoal"
            if self.obstacle_distance < self.safety_distance - self.epsilon:
                self.get_logger().info(f'Switching from {self.state} to AvoidObstacle')
                return "AvoidObstacle"
            return self.state
            
        elif self.state == "AvoidObstacle":
            if self.obstacle_distance >= self.safety_distance:
                self.get_logger().info(f'Switching from {self.state} to {self.follow_wall_direction}')
                return self.follow_wall_direction
            return self.state
    
    def get_goal_vector(self):
        # Goal vector in global frame
        goal = self.waypoints[self.current_waypoint_index]
        dx = goal[0] - self.current_position[0]
        dy = goal[1] - self.current_position[1]
        return dx, dy

    def get_wall_follow_vector(self):
        # This vector is in robot frame
        A, B = self.nearest_edge
        vec = A - B
        vec = vec / (np.linalg.norm(vec) + 1e-6)
        if A[0]*B[1] - A[1]*B[0] > 0:
            # AB is clockwise for obstacle
            fwcw_vector = -vec
            fwccw_vector = vec
        else:
            fwcw_vector = vec
            fwccw_vector = -vec
        return {"fwcw_vector": fwcw_vector, "fwccw_vector": fwccw_vector}

    def get_obstacle_avoidance_vector(self):
        # This vector is in robot frame
        nearest_point = self.nearest_point
        vec = -nearest_point
        vec = vec / (np.linalg.norm(vec) + 1e-6)
        return vec

    def get_move_vector(self):
        if self.task_completed:
            return None
        if self.state == "GoToGoal":
            return self.get_goal_vector()
        elif self.state in ["FWCW", "FWCCW"]:
            follow_vector = self.get_wall_follow_vector()[self.state.lower() + "_vector"]
            # Transform to global frame
            cos_yaw = math.cos(self.current_yaw)
            sin_yaw = math.sin(self.current_yaw)
            follow_global = np.array([
                cos_yaw * follow_vector[0] - sin_yaw * follow_vector[1],
                sin_yaw * follow_vector[0] + cos_yaw * follow_vector[1]
            ])
            return follow_global
        elif self.state == "AvoidObstacle":
            avoidance_vector = self.get_obstacle_avoidance_vector()
            # Transform to global frame
            cos_yaw = math.cos(self.current_yaw)
            sin_yaw = math.sin(self.current_yaw)
            avoidance_global = np.array([
                cos_yaw * avoidance_vector[0] - sin_yaw * avoidance_vector[1],
                sin_yaw * avoidance_vector[0] + cos_yaw * avoidance_vector[1]
            ])
            return avoidance_global

    def move(self, move_vector):
        twist = Twist()
        if self.task_completed:
            self.cmd_vel_publisher.publish(twist)
            return
        if move_vector is None:
            self.cmd_vel_publisher.publish(twist)
            return
        
        dx, dy = move_vector
        distance = math.sqrt(dx*dx + dy*dy)
        goal_angle = math.atan2(dy, dx)
        
        angle_error = goal_angle - self.current_yaw
        while angle_error > math.pi:
            angle_error -= 2 * math.pi
        while angle_error < -math.pi:
            angle_error += 2 * math.pi
        
        twist.linear.x = self.kp_linear * distance
        twist.angular.z = self.kp_angular * angle_error
        
        if abs(angle_error) > 0.5:
            twist.linear.x = 0.0
        
        twist.linear.x = max(-0.09, min(0.09, twist.linear.x))
        twist.angular.z = max(-0.6, min(0.6, twist.angular.z))
        
        self.cmd_vel_publisher.publish(twist)

    def control_loop(self):
        # self.get_logger().info(f'Position: {self.current_position}, Yaw: {self.current_yaw}')
        self.get_waypoint()
        self.process_obstacle_polygon()
        # publish visualization markers for nearest point/edge
        self.publish_markers()
        self.state = self.get_state()
        move_vector = self.get_move_vector()
        self.move(move_vector)

def main(args=None):
    rclpy.init(args=args)
    go_to_goal_node = GoToGoalNode()
    rclpy.spin(go_to_goal_node)
    go_to_goal_node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

