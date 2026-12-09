#!/usr/bin/env python3

'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script implements Task 2B of StrataCobot (SC) Theme (eYRC 2026-27).
*  Reads the map from /map, plans collision-free paths using distance-transform A*
*  with line-of-sight shortcutting, publishes on /ebot_path, monitors execution,
*  and calls /spawn_ore_package at the ore drop pose.
*
*****************************************************************************************
'''

# Team ID:          5466
# Author List:      Tejas Raut
# Filename:         task2B_planning.py
# Functions:        world_to_grid, grid_to_world, angle_diff,
#                   main
# Nodes:            Publishing Topics  - [ /ebot_path ]
#                   Subscribing Topics - [ /map, /odom ]
#                   Service Clients    - [ /spawn_ore_package ]


################### IMPORT MODULES #######################

import rclpy
import sys
import math
import heapq
import time
import numpy as np
import cv2

from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSHistoryPolicy, QoSReliabilityPolicy, QoSDurabilityPolicy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from std_msgs.msg import String
from std_srvs.srv import Trigger


##################### TASK CONSTANTS #######################

map_topic = '/map'
path_topic = '/ebot_path'
odom_topic = '/odom'
spawn_service = '/spawn_ore_package'
map_frame = 'map'

# The three points of the lap: (x, y) in metres and yaw in radians, in the map frame.
home_pose = (0.0, 0.0, 0.0)
ore_drop_pose = (6.0, 1.9, 0.0)
arm_pose = (0.0, 1.9, 3.14159)

# The lap, as (start, end) of each step, in the order they are driven.
steps = [
    (home_pose, ore_drop_pose),     # step 1: then request the ore package
    (ore_drop_pose, arm_pose),      # step 2
    (arm_pose, home_pose),          # step 3
]

ROBOT_RADIUS = 0.3956               # eBot chassis enclosing circle radius (m)
CLEARANCE_SAFE = 0.40               # Increased clearance to safely bypass shifted rocks in Task 3B
STATION_MIN_CLEAR = 0.30            # Relaxed clearance near stations (m)
PLAN_SCALE = 5                      # 25mm downsampled grid for high planning accuracy


def angle_diff(target, current):
    '''
    Description:    Computes shortest difference (target - current) wrapped to [-pi, pi].
    '''
    return (target - current + math.pi) % (2.0 * math.pi) - math.pi


##################### CLASS DEFINITION #######################

class ebot_planner(Node):
    '''
    ___CLASS___

    Description:    Class which serves the purpose to read the map, plan a path for each
                    step of the lap, publish it on /ebot_path, and request the ore package
                    at the end of step 1.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class ebot_planner
        '''
        super().__init__(
            'ebot_planner_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        latched = QoSProfile(
            depth=1,
            history=QoSHistoryPolicy.KEEP_LAST,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)

        ############ Topic SUBSCRIPTIONS ############
        self.map_sub = self.create_subscription(OccupancyGrid, map_topic, self.mapcb, latched)
        self.odom_sub = self.create_subscription(Odometry, odom_topic, self.odomcb, 10)

        ############ Topic PUBLISHERS ############
        self.path_pub = self.create_publisher(Path, path_topic, latched)
        self.ebot_status_pub = self.create_publisher(String, '/ebot_handover_status', 10)

        ############ Topic SUBSCRIPTIONS (Handover) ############
        self.arm_status_sub = self.create_subscription(
            String, '/arm_handover_status', self.arm_status_cb, 10
        )

        ############ Service CLIENTS ############
        self.spawn_client = self.create_client(Trigger, spawn_service)

        ############ Constructor VARIABLES/OBJECTS ############
        plan_rate = 0.1                                                                 # 10 Hz
        self.timer = self.create_timer(plan_rate, self.process_planning)

        self.grid = None
        self.map_info = None
        self.dist_m = None                                                              # Exact 5mm Euclidean distance map
        self.dist_p = None                                                              # Downsampled planning distance map
        self.plan_res = None
        self.H_p = None
        self.W_p = None

        self.odom_pos = None
        self.odom_yaw = None
        self.odom_vx = 0.0
        self.odom_wz = 0.0

        # State machine variables
        self.state = 0
        # 0: WAIT_INIT, 1: STEP1_PLAN, 2: STEP1_WAIT_ARRIVE, 3: STEP1_SPAWN,
        # 4: STEP1_WAIT_SETTLE, 5: STEP2_PLAN, 6: STEP2_WAIT_ARRIVE,
        # 7: STEP2_WAIT_ARM, 8: STEP3_PLAN, 9: STEP3_WAIT_ARRIVE, 10: DONE
        self.stationary_ticks = 0
        self.ore_spawn_requested = False
        self.ore_spawned = False
        self.ore_settle_start_time = None
        self.arm_wait_start_time = None
        self.arm_package_lifted = False

        self.get_logger().info('ebot_planner node initialized.')

    def arm_status_cb(self, msg):
        '''
        Description:    Callback when arm manipulation node signals package status.
        '''
        if msg.data == 'PACKAGE_LIFTED':
            self.arm_package_lifted = True
            self.get_logger().info('Received PACKAGE_LIFTED from arm! Ready for Leg 3 (Arm -> Home).')

    def mapcb(self, data):
        '''
        Description:    Callback function for the map topic.
                        Stores the grid and computes distance transforms for fast collision checking.
        '''
        if self.grid is not None:
            return

        self.map_info = data.info
        w, h, res = data.info.width, data.info.height, data.info.resolution
        ox, oy = data.info.origin.position.x, data.info.origin.position.y

        grid_raw = np.array(data.data, dtype=np.uint8).reshape((h, w))
        self.grid = grid_raw

        # Compute Euclidean distance transform (distance in meters to nearest obstacle)
        free_mask = (grid_raw == 0).astype(np.uint8)
        dist_cells = cv2.distanceTransform(free_mask, cv2.DIST_L2, 5)
        self.dist_m = dist_cells * res

        # Downsample for A* search
        self.plan_res = res * PLAN_SCALE
        self.H_p = h // PLAN_SCALE
        self.W_p = w // PLAN_SCALE

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (PLAN_SCALE, PLAN_SCALE))
        dist_eroded = cv2.erode(self.dist_m, kernel)
        self.dist_p = dist_eroded[::PLAN_SCALE, ::PLAN_SCALE][:self.H_p, :self.W_p]

        self.get_logger().info(
            f'Map received: {w}x{h} cells, resolution={res:.4f} m, origin=({ox:.2f}, {oy:.2f}). '
            f'Planning grid: {self.W_p}x{self.H_p} at {self.plan_res:.4f} m.'
        )

    def odomcb(self, data):
        '''
        Description:    Callback function for the odometry topic.
                        Receives position, orientation (yaw) and velocities of eBot.
        '''
        self.odom_pos = (data.pose.pose.position.x, data.pose.pose.position.y)
        q = data.pose.pose.orientation
        self.odom_yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                                   1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.odom_vx = data.twist.twist.linear.x
        self.odom_wz = data.twist.twist.angular.z

    def world_to_grid(self, x, y):
        '''
        Description:    Converts world coordinates to planning grid indices (row, col).
        '''
        ox, oy = self.map_info.origin.position.x, self.map_info.origin.position.y
        c = int((x - ox) / self.plan_res)
        r = int((y - oy) / self.plan_res)
        return max(0, min(self.H_p - 1, r)), max(0, min(self.W_p - 1, c))

    def grid_to_world(self, r, c):
        '''
        Description:    Converts planning grid indices (row, col) to world coordinates (x, y).
        '''
        ox, oy = self.map_info.origin.position.x, self.map_info.origin.position.y
        x = ox + (c + 0.5) * self.plan_res
        y = oy + (r + 0.5) * self.plan_res
        return x, y

    def line_safe_5mm(self, x0, y0, x1, y1, start_pos, end_pos, clearance_req=CLEARANCE_SAFE):
        '''
        Description:    Verifies that the line segment from (x0, y0) to (x1, y1)
                        strictly maintains safe clearance from all rocks on the 5mm map.
        '''
        ox, oy = self.map_info.origin.position.x, self.map_info.origin.position.y
        res = self.map_info.resolution
        w, h = self.map_info.width, self.map_info.height

        length = math.hypot(x1 - x0, y1 - y0)
        n_samples = max(2, int(length / 0.02))
        xs = np.linspace(x0, x1, n_samples)
        ys = np.linspace(y0, y1, n_samples)

        cols = np.clip(((xs - ox) / res), 0, w - 1).astype(int)
        rows = np.clip(((ys - oy) / res), 0, h - 1).astype(int)
        ds = self.dist_m[rows, cols]

        for i in range(1, n_samples - 1):
            d_st = math.hypot(xs[i] - start_pos[0], ys[i] - start_pos[1])
            d_gl = math.hypot(xs[i] - end_pos[0], ys[i] - end_pos[1])
            # Taper required clearance near start and goal stations
            req = clearance_req if min(d_st, d_gl) >= 0.5 else STATION_MIN_CLEAR
            if ds[i] < req:
                return False
        return True

    def plan_path(self, start, end):
        '''
        Description:    Plans a path from 'start' to 'end' that stays clear of every rock.
                        Uses adaptive clearance search starting from 0.46m down to 0.38m
                        to maximize buffer against shifted rocks in Task 3B.
        '''
        if self.dist_p is None:
            self.get_logger().error('Cannot plan path: distance map not ready.')
            return None

        for clr in [0.46, 0.43, 0.40, 0.38]:
            res = self._try_plan(start, end, clr)
            if res is not None:
                self.get_logger().info(f'Selected route with clearance {clr:.2f} m.')
                return res
        return None

    def _try_plan(self, start, end, clearance_req):
        start_pos = (start[0], start[1])
        end_pos = (end[0], end[1])

        sr, sc = self.world_to_grid(start_pos[0], start_pos[1])
        gr, gc = self.world_to_grid(end_pos[0], end_pos[1])

        # Build costmap: obstacle if clearance < clearance_req, except near stations
        costmap = (self.dist_p < clearance_req).copy()
        for r in range(self.H_p):
            for c in range(self.W_p):
                wx, wy = self.grid_to_world(r, c)
                d_st = math.hypot(wx - start_pos[0], wy - start_pos[1])
                d_gl = math.hypot(wx - end_pos[0], wy - end_pos[1])
                if min(d_st, d_gl) < 0.5:
                    if self.dist_p[r, c] >= STATION_MIN_CLEAR:
                        costmap[r, c] = False

        costmap[sr, sc] = False
        costmap[gr, gc] = False

        # A* Search
        dist = np.full((self.H_p, self.W_p), np.inf, dtype=np.float32)
        parent_r = np.full((self.H_p, self.W_p), -1, dtype=np.int16)
        parent_c = np.full((self.H_p, self.W_p), -1, dtype=np.int16)
        visited = np.zeros((self.H_p, self.W_p), dtype=bool)

        dist[sr, sc] = 0.0
        moves = [
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)
        ]

        pq = [(math.hypot(sr - gr, sc - gc), 0.0, sr, sc)]
        while pq:
            f, g, r, c = heapq.heappop(pq)
            if visited[r, c]:
                continue
            visited[r, c] = True
            if r == gr and c == gc:
                break
            for dr, dc, weight in moves:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.H_p and 0 <= nc < self.W_p and not costmap[nr, nc] and not visited[nr, nc]:
                    ng = g + weight
                    if ng < dist[nr, nc]:
                        dist[nr, nc] = ng
                        parent_r[nr, nc] = r
                        parent_c[nr, nc] = c
                        h = math.hypot(nr - gr, nc - gc)
                        heapq.heappush(pq, (ng + h, ng, nr, nc))

        if not visited[gr, gc]:
            return None

        # Reconstruct path
        raw_path = []
        curr_r, curr_c = gr, gc
        while curr_r != -1:
            raw_path.append((int(curr_r), int(curr_c)))
            curr_r, curr_c = parent_r[curr_r, curr_c], parent_c[curr_r, curr_c]
        raw_path.reverse()

        # Convert to world coordinates
        world_pts = [self.grid_to_world(r, c) for r, c in raw_path]
        world_pts[0] = (start_pos[0], start_pos[1])
        world_pts[-1] = (end_pos[0], end_pos[1])

        # Shortcut using line-of-sight checks on full 5mm costmap
        short_pts = [world_pts[0]]
        curr_i = 0
        while curr_i < len(world_pts) - 1:
            next_i = len(world_pts) - 1
            while next_i > curr_i + 1:
                p0 = world_pts[curr_i]
                p1 = world_pts[next_i]
                if self.line_safe_5mm(p0[0], p0[1], p1[0], p1[1], start_pos, end_pos, clearance_req):
                    break
                next_i -= 1
            short_pts.append(world_pts[next_i])
            curr_i = next_i

        # Optimize intermediate waypoints for maximum path efficiency
        for _ in range(3):
            for i in range(1, len(short_pts) - 1):
                p_prev = short_pts[i - 1]
                p_curr = short_pts[i]
                p_next = short_pts[i + 1]
                best_pt = p_curr
                best_cost = math.hypot(p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]) + math.hypot(p_next[0] - p_curr[0], p_next[1] - p_curr[1])
                for r_step in [0.12, 0.06, 0.03, 0.01]:
                    for angle in np.linspace(0, 2.0 * math.pi, 16, endpoint=False):
                        cand = (best_pt[0] + r_step * math.cos(angle), best_pt[1] + r_step * math.sin(angle))
                        if self.line_safe_5mm(p_prev[0], p_prev[1], cand[0], cand[1], start_pos, end_pos, clearance_req) and \
                           self.line_safe_5mm(cand[0], cand[1], p_next[0], p_next[1], start_pos, end_pos, clearance_req):
                            c = math.hypot(cand[0] - p_prev[0], cand[1] - p_prev[1]) + math.hypot(p_next[0] - cand[0], p_next[1] - cand[1])
                            if c < best_cost:
                                best_cost = c
                                best_pt = cand
                short_pts[i] = best_pt

        path_len = sum(math.hypot(short_pts[i+1][0] - short_pts[i][0],
                                  short_pts[i+1][1] - short_pts[i][1])
                       for i in range(len(short_pts) - 1))
        self.get_logger().info(
            f'Planned path from ({start[0]:.2f}, {start[1]:.2f}) to ({end[0]:.2f}, {end[1]:.2f}): '
            f'{len(short_pts)} waypoints, length = {path_len:.2f} m.'
        )
        return short_pts
        return short_pts

    def publish_path(self, points, start, end):
        '''
        Description:    Publishes 'points' on /ebot_path as a nav_msgs/Path.
                        Interpolates poses at 0.15m intervals so the path forms a smooth,
                        densely sampled polyline. Poses are oriented along the path segment,
                        with the first and last poses exactly matching start and end yaws.
        '''
        path = Path()
        path.header.frame_id = map_frame
        path.header.stamp = self.get_clock().now().to_msg()

        # Generate densely interpolated waypoints along shortcut path
        dense_points = []
        for i in range(len(points) - 1):
            p0 = points[i]
            p1 = points[i + 1]
            seg_len = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            step_size = 0.15
            num_sub = max(1, int(seg_len / step_size))
            for k in range(num_sub):
                t = k / float(num_sub)
                dense_points.append((p0[0] + t * (p1[0] - p0[0]),
                                     p0[1] + t * (p1[1] - p0[1])))
        dense_points.append((end[0], end[1]))

        # Exact start and end positions
        dense_points[0] = (start[0], start[1])
        dense_points[-1] = (end[0], end[1])

        num_poses = len(dense_points)
        for i, (px, py) in enumerate(dense_points):
            pose = PoseStamped()
            pose.header.frame_id = map_frame
            pose.header.stamp = path.header.stamp
            pose.pose.position.x = float(px)
            pose.pose.position.y = float(py)
            pose.pose.position.z = 0.0

            if i == 0:
                yaw = start[2]
            elif i == num_poses - 1:
                yaw = end[2]
            else:
                p_next = dense_points[i + 1]
                yaw = math.atan2(p_next[1] - py, p_next[0] - px)

            pose.pose.orientation.x = 0.0
            pose.pose.orientation.y = 0.0
            pose.pose.orientation.z = math.sin(yaw / 2.0)
            pose.pose.orientation.w = math.cos(yaw / 2.0)
            path.poses.append(pose)

        self.path_pub.publish(path)
        self.get_logger().info(f'Published path with {len(path.poses)} poses on {path_topic}.')

    def request_ore_package(self):
        '''
        Description:    Calls /spawn_ore_package once the eBot stands still on the ore drop pose.
        '''
        if not self.spawn_client.service_is_ready():
            self.get_logger().warn('Waiting for /spawn_ore_package service...')
            return

        self.get_logger().info('Calling /spawn_ore_package service...')
        self.ore_spawn_requested = True
        req = Trigger.Request()
        future = self.spawn_client.call_async(req)
        future.add_done_callback(self.spawn_done_callback)

    def spawn_done_callback(self, future):
        '''
        Description:    Callback when /spawn_ore_package returns.
        '''
        try:
            res = future.result()
            self.get_logger().info(f'Spawn ore package response: success={res.success}, message="{res.message}"')
            if res.success:
                self.ore_spawned = True
                self.ore_settle_start_time = self.get_clock().now()
                self.state = 4  # STEP1_WAIT_SETTLE
            else:
                self.get_logger().warn('Spawn ore package returned false, will retry...')
                self.ore_spawn_requested = False
        except Exception as e:
            self.get_logger().error(f'Spawn service call failed: {e}')
            self.ore_spawn_requested = False

    def is_standing_still_at(self, target_pose, dist_tol=0.29, yaw_tol=0.14):
        '''
        Description:    Checks whether the eBot is standing still within tolerance of target pose.
                        Accepts either 0.0 or +-3.14 at ore drop pose and arm pose as specified.
        '''
        if self.odom_pos is None or self.odom_yaw is None:
            return False

        tx, ty, tyaw = target_pose
        dist = math.hypot(self.odom_pos[0] - tx, self.odom_pos[1] - ty)

        # Ore drop pose and arm pose permit either 0.0 or +-3.14 rad
        if math.hypot(tx - ore_drop_pose[0], ty - ore_drop_pose[1]) < 0.3 or \
           math.hypot(tx - arm_pose[0], ty - arm_pose[1]) < 0.3:
            yaw_err = min(abs(angle_diff(0.0, self.odom_yaw)),
                          abs(angle_diff(3.14159, self.odom_yaw)))
        else:
            yaw_err = abs(angle_diff(tyaw, self.odom_yaw))

        is_stopped = (abs(self.odom_vx) < 0.015 and abs(self.odom_wz) < 0.015)

        return (dist <= dist_tol) and (yaw_err <= yaw_tol) and is_stopped

    def process_planning(self):
        '''
        Description:    Timer function used to plan, publish and request, step by step.
        '''
        if self.grid is None or self.odom_pos is None:
            return

        # STATE 0: WAIT_INIT (ensure robot is at Home and stationary)
        if self.state == 0:
            if math.hypot(self.odom_pos[0] - home_pose[0], self.odom_pos[1] - home_pose[1]) < 0.2:
                self.get_logger().info('eBot ready at Home pose. Starting Step 1.')
                self.state = 1

        # STATE 1: STEP 1 PLAN & PUBLISH (Home -> Ore Drop)
        elif self.state == 1:
            st = (home_pose[0], home_pose[1], 0.0)
            gl = (ore_drop_pose[0], ore_drop_pose[1], 0.0)
            pts = self.plan_path(st, gl)
            if pts:
                self.publish_path(pts, st, gl)
                self.stationary_ticks = 0
                self.state = 2
                self.get_logger().info('Step 1 path published. Waiting for follower to reach Ore Drop pose.')

        # STATE 2: STEP 1 WAIT ARRIVAL AT ORE DROP POSE
        elif self.state == 2:
            target = (ore_drop_pose[0], ore_drop_pose[1], 0.0)
            if self.is_standing_still_at(target):
                self.stationary_ticks += 1
                if self.stationary_ticks >= 3:  # 0.3 second stable
                    self.get_logger().info('eBot standing still at Ore Drop pose. Requesting package.')
                    self.state = 3
            else:
                self.stationary_ticks = 0

        # STATE 3: STEP 1 REQUEST ORE PACKAGE
        elif self.state == 3:
            if not self.ore_spawn_requested:
                self.request_ore_package()

        # STATE 4: STEP 1 WAIT FOR ORE TO SETTLE
        elif self.state == 4:
            if self.ore_settle_start_time is not None:
                elapsed = (self.get_clock().now() - self.ore_settle_start_time).nanoseconds * 1e-9
                if elapsed >= 0.8:
                    self.get_logger().info('Ore package settled on deck. Proceeding to Step 2.')
                    self.state = 5

        # STATE 5: STEP 2 PLAN & PUBLISH (Ore Drop -> Arm Pose)
        elif self.state == 5:
            st = (ore_drop_pose[0], ore_drop_pose[1], 0.0)
            gl = (arm_pose[0], arm_pose[1], arm_pose[2])
            pts = self.plan_path(st, gl)
            if pts:
                self.publish_path(pts, st, gl)
                self.stationary_ticks = 0
                self.state = 6
                self.get_logger().info('Step 2 path published. Waiting for follower to reach Arm pose.')

        # STATE 6: STEP 2 WAIT ARRIVAL AT ARM POSE
        elif self.state == 6:
            target = (arm_pose[0], arm_pose[1], arm_pose[2])
            if self.is_standing_still_at(target):
                self.stationary_ticks += 1
                if self.stationary_ticks >= 3:  # 0.3 second stable
                    self.get_logger().info('eBot standing still at Arm pose. Signaling EBOT_READY to arm.')
                    msg = String()
                    msg.data = 'EBOT_READY'
                    self.ebot_status_pub.publish(msg)
                    self.arm_wait_start_time = self.get_clock().now()
                    self.stationary_ticks = 0
                    self.state = 7
            else:
                self.stationary_ticks = 0

        # STATE 7: STEP 2 WAIT AT ARM POSE FOR PACKAGE LIFT
        elif self.state == 7:
            if self.stationary_ticks % 10 == 0:
                msg = String()
                msg.data = 'EBOT_READY'
                self.ebot_status_pub.publish(msg)
            self.stationary_ticks += 1
            if self.arm_package_lifted:
                self.get_logger().info('Package lifted confirmed by arm! Proceeding to Step 3 (Arm -> Home).')
                self.state = 8

        # STATE 8: STEP 3 PLAN & PUBLISH (Arm Pose -> Home)
        elif self.state == 8:
            st = (arm_pose[0], arm_pose[1], arm_pose[2])
            gl = (home_pose[0], home_pose[1], home_pose[2])
            pts = self.plan_path(st, gl)
            if pts:
                self.publish_path(pts, st, gl)
                self.stationary_ticks = 0
                self.state = 9
                self.get_logger().info('Step 3 path published. Waiting for follower to reach Home.')

        # STATE 9: STEP 3 WAIT ARRIVAL AT HOME
        elif self.state == 9:
            target = (home_pose[0], home_pose[1], home_pose[2])
            if self.is_standing_still_at(target):
                self.stationary_ticks += 1
                if self.stationary_ticks >= 3:  # 0.3 second stable
                    self.get_logger().info('TASK 3A eBot COMPLETE: eBot successfully returned to Home!')
                    msg = String()
                    msg.data = 'EBOT_HOME_COMPLETE'
                    self.ebot_status_pub.publish(msg)
                    self.state = 10
                    print('\n' + '='*65, flush=True)
                    print('>>> [SUCCESS] TASK 3A eBot COMPLETE: eBot standing still at Home! <<<', flush=True)
                    print('='*65 + '\n', flush=True)
            else:
                self.stationary_ticks = 0

        # STATE 10: COMPLETED
        elif self.state == 10:
            pass


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the
                    ebot_planner class to perform its task
    '''
    rclpy.init(args=sys.argv)
    ebot_planner_class = ebot_planner()
    rclpy.spin(ebot_planner_class)
    ebot_planner_class.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
