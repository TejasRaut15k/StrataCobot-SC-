#!/usr/bin/env python3

import rclpy
import sys
import math
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path
from rclpy.qos import qos_profile_sensor_data, QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy, QoSHistoryPolicy
from sensor_msgs.msg import LaserScan

path_topic = '/ebot_path'
odom_topic = '/odom'
scan_topic = '/scan'
cmd_topic = '/cmd_vel'

max_linear_mps = 0.5
max_angular_rps = 1.0

class ebot_nav(Node):
    def __init__(self):
        super().__init__('ebot_nav_node', parameter_overrides=[rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)])
        
        path_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL
        )
        self.path_sub = self.create_subscription(Path, path_topic, self.pathcb, path_qos)
        self.odom_sub = self.create_subscription(Odometry, odom_topic, self.odomcb, 10)
        self.scan_sub = self.create_subscription(LaserScan, scan_topic, self.scancb, qos_profile_sensor_data)
        
        self.cmd_pub = self.create_publisher(Twist, cmd_topic, 10)
        
        control_rate = 0.05
        self.timer = self.create_timer(control_rate, self.process_navigation)
        
        self.route = []
        self.odom_pos = None
        self.odom_yaw = None
        self.scan_data = None
        
        self.current_wp_idx = 0
        self.is_done = False

    def pathcb(self, data):
        if not self.route:
            for pose in data.poses:
                self.route.append((pose.pose.position.x, pose.pose.position.y))
            self.get_logger().info(f"Received {len(self.route)} waypoints.")

    def odomcb(self, data):
        self.odom_pos = data.pose.pose.position
        q = data.pose.pose.orientation
        self.odom_yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

    def scancb(self, data):
        self.scan_data = data

    def process_navigation(self):
        if not self.route or self.odom_pos is None or self.scan_data is None:
            return

        if self.is_done:
            msg = Twist()
            self.cmd_pub.publish(msg)
            return

        tx, ty = self.route[self.current_wp_idx]
        x, y = self.odom_pos.x, self.odom_pos.y
        yaw = self.odom_yaw

        distance = math.hypot(tx - x, ty - y)
        if distance < 0.5:
            self.current_wp_idx += 1
            self.get_logger().info(f"Waypoint {self.current_wp_idx} reached.")
            if self.current_wp_idx >= len(self.route):
                self.is_done = True
                msg = Twist()
                self.cmd_pub.publish(msg)
                self.get_logger().info("All waypoints reached.")
                return
            tx, ty = self.route[self.current_wp_idx]
            distance = math.hypot(tx - x, ty - y)

        # APF logic
        K_att = 2.0
        goal_angle = math.atan2(ty - y, tx - x)
        goal_heading = self.wrap_angle(goal_angle - yaw)
        
        F_att_x = K_att * math.cos(goal_heading)
        F_att_y = K_att * math.sin(goal_heading)

        K_rep = 0.05
        d_max = 0.8
        F_rep_x = 0.0
        F_rep_y = 0.0

        for i, r in enumerate(self.scan_data.ranges):
            if math.isfinite(r) and self.scan_data.range_min <= r <= self.scan_data.range_max:
                if r < d_max:
                    angle = self.scan_data.angle_min + i * self.scan_data.angle_increment
                    force_mag = K_rep * (1.0/r - 1.0/d_max) * (1.0/(r**2))
                    F_rep_x += force_mag * math.cos(angle + math.pi)
                    F_rep_y += force_mag * math.sin(angle + math.pi)
                    
        F_tot_x = F_att_x + F_rep_x
        F_tot_y = F_att_y + F_rep_y
        
        desired_heading = math.atan2(F_tot_y, F_tot_x)
        
        Kp_ang = 2.0
        angular_z = Kp_ang * desired_heading
        angular_z = max(min(angular_z, max_angular_rps), -max_angular_rps)
        
        Kp_lin = 0.5
        linear_x = Kp_lin * distance * max(0.0, 1.0 - abs(desired_heading)/(math.pi/2))
        linear_x = max(min(linear_x, max_linear_mps), 0.0)

        if abs(desired_heading) > math.pi/2:
            linear_x = 0.0
            
        msg = Twist()
        msg.linear.x = float(linear_x)
        msg.angular.z = float(angular_z)
        self.cmd_pub.publish(msg)

    def wrap_angle(self, angle):
        return math.atan2(math.sin(angle), math.cos(angle))

def main():
    rclpy.init(args=sys.argv)
    node = ebot_nav()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
