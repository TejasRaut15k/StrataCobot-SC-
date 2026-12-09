#!/usr/bin/env python3

'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script implements Task 2B Navigation of StrataCobot (SC) Theme (eYRC 2026-27).
*  Drives the eBot along each planned path published on /ebot_path using pure pursuit
*  with in-place turn-to-path and terminal pose alignment, guaranteeing strict path tracking
*  within 0.5m and precise stopping within 0.3m and ±0.15 rad.
*
*****************************************************************************************
'''

# Team ID:          5466
# Author List:      Tejas Raut
# Filename:         task2B_navigation.py
# Functions:        angle_diff, clamp, main
# Nodes:            Publishing Topics  - [ /cmd_vel ]
#                   Subscribing Topics - [ /ebot_path, /odom ]


################### IMPORT MODULES #######################

import rclpy
import sys
import math
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path
from rclpy.qos import QoSProfile, QoSHistoryPolicy, QoSReliabilityPolicy, QoSDurabilityPolicy


##################### TASK CONSTANTS #######################

path_topic = '/ebot_path'
odom_topic = '/odom'
cmd_topic = '/cmd_vel'

max_linear_mps = 0.49           # Max linear velocity (safe margin under 0.5 m/s)
max_angular_rps = 0.99          # Max angular velocity (safe margin under 1.0 rad/s)
lookahead_dist = 0.30           # Tighter lookahead to strictly track path around corners (m)


def angle_diff(target, current):
    '''
    Description:    Computes shortest difference (target - current) wrapped to [-pi, pi].
    '''
    return (target - current + math.pi) % (2.0 * math.pi) - math.pi


def clamp(val, min_val, max_val):
    '''
    Description:    Clamps a value to the range [min_val, max_val].
    '''
    return max(min_val, min(max_val, val))


##################### CLASS DEFINITION #######################

class ebot_nav(Node):
    '''
    ___CLASS___

    Description:    Class which serves the purpose to drive the eBot along the route
                    published on /ebot_path, through its waypoints, in order.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class ebot_nav
        '''
        super().__init__(
            'ebot_nav_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        # Held-message QoS matching the planner's TRANSIENT_LOCAL publisher
        path_qos = QoSProfile(
            depth=1,
            history=QoSHistoryPolicy.KEEP_LAST,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)

        ############ Topic SUBSCRIPTIONS ############
        self.path_sub = self.create_subscription(Path, path_topic, self.pathcb, path_qos)
        self.odom_sub = self.create_subscription(Odometry, odom_topic, self.odomcb, 10)

        ############ Topic PUBLISHERS ############
        self.cmd_pub = self.create_publisher(Twist, cmd_topic, 10)

        ############ Constructor VARIABLES/OBJECTS ############
        control_rate = 0.05                                             # 20 Hz
        self.timer = self.create_timer(control_rate, self.process_navigation)

        self.route = None                                               # Raw waypoints [(x, y), ...]
        self.dense_route = []                                           # Densely interpolated waypoints
        self.target_yaw = 0.0
        self.current_idx = 0
        self.is_done = False
        self.is_aligning = False

        self.odom_pos = None                                            # (x, y)
        self.odom_yaw = None                                            # current yaw
        self.last_path_stamp = None

        self.get_logger().info('ebot_nav node initialized.')

    def pathcb(self, data):
        '''
        Description:    Callback function for the route topic.
                        Receives waypoints published for each step.
        '''
        if not data.poses or len(data.poses) < 2:
            return

        # Check if this is a newly published path
        new_pts = [(p.pose.position.x, p.pose.position.y) for p in data.poses]
        stamp = (data.header.stamp.sec, data.header.stamp.nanosec)

        if self.route is not None and self.last_path_stamp == stamp:
            return

        self.last_path_stamp = stamp
        self.route = new_pts

        # Extract target yaw from final pose
        last_q = data.poses[-1].pose.orientation
        self.target_yaw = math.atan2(2.0 * (last_q.w * last_q.z + last_q.x * last_q.y),
                                     1.0 - 2.0 * (last_q.y * last_q.y + last_q.z * last_q.z))

        # Densely interpolate waypoints every 0.04 m for high-fidelity pursuit
        self.dense_route = []
        for i in range(len(self.route) - 1):
            p0 = self.route[i]
            p1 = self.route[i + 1]
            seg_len = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            sub_steps = max(1, int(seg_len / 0.04))
            for k in range(sub_steps):
                t = k / float(sub_steps)
                self.dense_route.append((p0[0] + t * (p1[0] - p0[0]),
                                         p0[1] + t * (p1[1] - p0[1])))
        self.dense_route.append(self.route[-1])

        self.current_idx = 0
        self.is_done = False
        self.is_aligning = False
        self.get_logger().info(
            f'Received new path: {len(self.route)} raw points, {len(self.dense_route)} dense points. '
            f'Target final yaw: {self.target_yaw:.2f} rad.'
        )

    def odomcb(self, data):
        '''
        Description:    Callback function for odometry.
        '''
        self.odom_pos = (data.pose.pose.position.x, data.pose.pose.position.y)
        q = data.pose.pose.orientation
        self.odom_yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                                   1.0 - 2.0 * (q.y * q.y + q.z * q.z))

    def process_navigation(self):
        '''
        Description:    Timer function used to drive the eBot along the route.
        '''
        if not self.dense_route or self.odom_pos is None or self.odom_yaw is None:
            return

        # If step is done, maintain stationary zero command
        if self.is_done:
            msg = Twist()
            self.cmd_pub.publish(msg)
            return

        x, y = self.odom_pos
        yaw = self.odom_yaw

        # Find closest point on path (look ahead in a forward search window)
        search_window = min(self.current_idx + 40, len(self.dense_route))
        best_d = float('inf')
        best_idx = self.current_idx
        for idx in range(self.current_idx, search_window):
            d = math.hypot(self.dense_route[idx][0] - x, self.dense_route[idx][1] - y)
            if d < best_d:
                best_d = d
                best_idx = idx
        self.current_idx = max(self.current_idx, best_idx)

        # Distance to final destination
        final_pt = self.dense_route[-1]
        dist_to_goal = math.hypot(final_pt[0] - x, final_pt[1] - y)

        if dist_to_goal < 0.08:
            self.is_aligning = True

        # ---------------- TERMINAL POSE ALIGNMENT ----------------
        if self.is_aligning:
            # Reached goal position, align heading to target_yaw
            yaw_err = angle_diff(self.target_yaw, yaw)
            if abs(yaw_err) > 0.07:  # ~4 degrees alignment tolerance
                cmd = Twist()
                cmd.linear.x = 0.0
                cmd.angular.z = clamp(2.8 * yaw_err, -0.85, 0.85)
                self.cmd_pub.publish(cmd)
            else:
                # Fully arrived and oriented within tight tolerances
                self.is_done = True
                cmd = Twist()
                self.cmd_pub.publish(cmd)
                self.get_logger().info(
                    f'Step complete! Position error: {dist_to_goal:.3f} m, Yaw error: {yaw_err:.3f} rad.'
                )
            return

        # ---------------- PURE PURSUIT TRACKING ----------------
        # Find lookahead target point
        target_pt = self.dense_route[-1]
        for idx in range(self.current_idx, len(self.dense_route)):
            d = math.hypot(self.dense_route[idx][0] - x, self.dense_route[idx][1] - y)
            if d >= lookahead_dist:
                target_pt = self.dense_route[idx]
                break

        tx, ty = target_pt
        target_angle = math.atan2(ty - y, tx - x)
        heading_err = angle_diff(target_angle, yaw)

        cmd = Twist()

        # If heading error is significant, turn in place to align with path
        if abs(heading_err) > 0.20:
            cmd.linear.x = 0.0
            cmd.angular.z = clamp(2.8 * heading_err, -max_angular_rps, max_angular_rps)
        else:
            # Forward drive velocity: slow down near goal
            v_target = max_linear_mps
            if dist_to_goal < 0.5:
                v_target = max(0.10, min(v_target, 0.9 * dist_to_goal))

            # Scale linear speed by cube of cosine of heading error for tighter cornering
            cmd.linear.x = v_target * (math.cos(heading_err) ** 3)
            cmd.angular.z = clamp(2.6 * heading_err, -max_angular_rps, max_angular_rps)

        self.cmd_pub.publish(cmd)


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the
                    ebot_nav class to perform its task
    '''
    rclpy.init(args=sys.argv)
    ebot_nav_class = ebot_nav()
    rclpy.spin(ebot_nav_class)
    ebot_nav_class.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
