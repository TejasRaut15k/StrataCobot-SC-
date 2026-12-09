#!/usr/bin/env python3
"""Task 2A manipulation controller for the e-Yantra StrataCobot theme.

Continuous Cartesian velocity servoing controller for Kepler Colony Task 2A.
- Pure upward Cartesian lift from spawn pose.
- 100% operation in delta_twist_controller (zero controller switching, buttery smooth).
- Fluid continuous-arc transit via clearance waypoints without intermediate stops.
- First-try grab: calibrated pickup depth (-0.0025m) with contact force and magnet latching.
- Correct container mapping (grounded in sorting_containers.jpg & reference video):
    Top Box (farthest from hopper, -0.0763, 0.5280): azurite (blue)
    Middle Box (-0.4097, 0.5280):                   malachite (green)
    Bottom Box (nearest to hopper, -0.7430, 0.5280): vanadinite (orange)
"""

import math
import sys

import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import PoseStamped, TwistStamped
from rclpy.node import Node
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32, Int32, String
from std_srvs.srv import SetBool, Trigger


# ---------------------------------------------------------------------------
# Task / frame constants
# ---------------------------------------------------------------------------

ALL_POSSIBLE_ORES = (
    'azurite_ore_1', 'azurite_ore_2',
    'malachite_ore_1', 'malachite_ore_2',
    'vanadinite_ore_1', 'vanadinite_ore_2',
)
TARGET_ITEM_COUNT = 5  # 4 conveyor ores + 1 ore package

CONTAINER_XY = {
    'azurite': (-0.0763, 0.5280),     # Top container (farthest from hopper / near arm mount)
    'malachite': (-0.4097, 0.5280),   # Middle container
    'vanadinite': (-0.6850, 0.5300),  # Bottom container (nearest to hopper - centered)
}

HOPPER_XY = (-0.8000, 0.0000)
HOPPER_DROP_Z = 0.3000
CLEARANCE_WAYPOINT_XY = (0.0000, 0.3500)

# High-clearance intermediate point routing safely between conveyor and containers
VIA_POINT_XY = (-0.6000, 0.0000)

# Ore height compensation: TF is published at ore geometric center (0.0762 / 2 = 0.0381 m)
ORE_HALF_HEIGHT = 0.0381

BASE_FRAME = 'base_link'


class Task3AManipulation(Node):
    def __init__(self):
        super().__init__(
            'task3a_manipulation_node',
            parameter_overrides=[
                rclpy.parameter.Parameter(
                    'use_sim_time', rclpy.Parameter.Type.BOOL, True
                )
            ],
        )

        # Clearance height, container drop level, and pickup calibration
        self.declare_parameter('safe_z', 0.38)
        self.declare_parameter('container_z', 0.320)
        self.declare_parameter('pickup_z_offset', -0.0080)
        self.declare_parameter('min_grasp_force', 0.35)
        self.declare_parameter('max_pick_retries', 3)

        self.safe_z = float(self.get_parameter('safe_z').value)
        self.container_z = float(self.get_parameter('container_z').value)
        self.pickup_z_offset = float(self.get_parameter('pickup_z_offset').value)
        self.min_grasp_force = float(self.get_parameter('min_grasp_force').value)
        self.max_pick_retries = int(self.get_parameter('max_pick_retries').value)

        # Servo twist publisher
        self.twist_pub = self.create_publisher(
            TwistStamped, '/delta_twist_cmds', 10
        )

        # Handover communication with eBot
        self.arm_status_pub = self.create_publisher(
            String, '/arm_handover_status', 10
        )
        self.ebot_status_sub = self.create_subscription(
            String, '/ebot_handover_status', self._ebot_status_cb, 10
        )

        # Feedback subscriptions
        self.create_subscription(PoseStamped, '/tcp_pose_raw', self._tcp_cb, 20)
        self.create_subscription(JointState, '/joint_states', self._joint_cb, 50)
        self.create_subscription(Int32, '/arm_status', self._status_cb, 10)
        self.create_subscription(
            Float32, '/ur7e/end_effector/force_magnitude', self._force_cb, 10
        )

        # Services
        self.magnet_cli = self.create_client(SetBool, '/magnet')
        self.magnet_status_cli = self.create_client(Trigger, '/magnet_status')
        self.unlock_cli = self.create_client(Trigger, '/ur_arm_controller/unlock_protective_stop')

        # Ore TF listener
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # Feedback variables
        self.tcp_pose = None
        self.joint_positions = {}
        self.arm_status = 0
        self.force_mag = 0.0
        self.magnet_on_requested = False
        self.magnet_holding = False
        self.magnet_status_pending = False

        # Handover state
        self.ebot_ready = False
        self.ebot_done = False
        self.package_delivered = False

        # State machine
        self.state = 'INITIAL_LIFT'
        self.previous_state = None
        self.current_ore = None
        self.delivered_ores = set()
        self.transported_count = 0
        self.pick_retries = 0

        self.target_x = 0.0
        self.target_y = 0.0
        self.target_z = 0.0
        self.target_queue = []
        self.ore_pick_z = 0.0

        self.wait_start = None
        self.verify_start = None
        self.tick = 0
        self.fault_reported = False

        # Slew-rate velocity tracking for fast, smooth motion
        self.current_cmd_linear = np.array([0.0, 0.0, 0.0])
        self.current_cmd_angular = np.array([0.0, 0.0, 0.0])

        self.max_lin_accel = 0.70   # m/s^2 acceleration limit (controller limit 0.80)
        self.max_ang_accel = 0.70   # rad/s^2 angular acceleration limit (controller limit 0.80)
        self.max_linear = 0.22      # m/s velocity cap (controller limit 0.25)
        self.max_angular = 0.45     # rad/s angular velocity cap (controller limit 0.60)
        self.dt = 0.05              # 20 Hz loop period

        self.timer = self.create_timer(0.05, self._control)  # 20 Hz
        self.get_logger().info(
            'Task 3A Continuous Cartesian Manipulation initialized.'
        )

    # ------------------------------------------------------------------
    # Feedback Callbacks
    # ------------------------------------------------------------------

    def _tcp_cb(self, msg):
        self.tcp_pose = msg.pose

    def _joint_cb(self, msg):
        for name, position in zip(msg.name, msg.position):
            self.joint_positions[name] = float(position)

    def _status_cb(self, msg):
        self.arm_status = int(msg.data)

    def _force_cb(self, msg):
        self.force_mag = float(msg.data)

    def _ebot_status_cb(self, msg):
        if msg.data == 'EBOT_READY':
            self.ebot_ready = True
            self.get_logger().info('Received EBOT_READY from eBot.')
        elif msg.data == 'EBOT_HOME_COMPLETE':
            self.ebot_done = True
            self.get_logger().info('Received EBOT_HOME_COMPLETE from eBot.')

    # ------------------------------------------------------------------
    # Velocity Commands & Orientation Servoing
    # ------------------------------------------------------------------

    def _pub_twist(self, vx, vy, vz, wx=0.0, wy=0.0, wz=0.0, raw=False):
        target_lin = np.array([float(vx), float(vy), float(vz)], dtype=float)
        lin_norm = float(np.linalg.norm(target_lin))
        if lin_norm > self.max_linear:
            target_lin = target_lin * (self.max_linear / lin_norm)

        target_ang = np.array([float(wx), float(wy), float(wz)], dtype=float)
        ang_norm = float(np.linalg.norm(target_ang))
        if ang_norm > self.max_angular:
            target_ang = target_ang * (self.max_angular / ang_norm)

        if raw:
            self.current_cmd_linear = target_lin
            self.current_cmd_angular = target_ang
        else:
            # Linear acceleration slew-rate limiting
            d_lin = target_lin - self.current_cmd_linear
            d_lin_norm = float(np.linalg.norm(d_lin))
            max_lin_step = self.max_lin_accel * self.dt
            if d_lin_norm > max_lin_step:
                self.current_cmd_linear = self.current_cmd_linear + d_lin * (max_lin_step / d_lin_norm)
            else:
                self.current_cmd_linear = target_lin

            # Angular acceleration slew-rate limiting
            d_ang = target_ang - self.current_cmd_angular
            d_ang_norm = float(np.linalg.norm(d_ang))
            max_ang_step = self.max_ang_accel * self.dt
            if d_ang_norm > max_ang_step:
                self.current_cmd_angular = self.current_cmd_angular + d_ang * (max_ang_step / d_ang_norm)
            else:
                self.current_cmd_angular = target_ang

        message = TwistStamped()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = BASE_FRAME
        message.twist.linear.x = float(self.current_cmd_linear[0])
        message.twist.linear.y = float(self.current_cmd_linear[1])
        message.twist.linear.z = float(self.current_cmd_linear[2])
        message.twist.angular.x = float(self.current_cmd_angular[0])
        message.twist.angular.y = float(self.current_cmd_angular[1])
        message.twist.angular.z = float(self.current_cmd_angular[2])
        self.twist_pub.publish(message)

    def _stop_commands(self):
        self.current_cmd_linear = np.zeros(3)
        self.current_cmd_angular = np.zeros(3)
        try:
            self._pub_twist(0.0, 0.0, 0.0, raw=True)
        except Exception:
            pass

    def _orient_error(self, target_direction):
        """P-control angular velocity to align the tool's local Z axis,
        with null-space wrist_3 centering to prevent joint winding and protective stops."""
        try:
            quaternion = self.tcp_pose.orientation
            rotation = Rotation.from_quat([
                quaternion.x, quaternion.y, quaternion.z, quaternion.w
            ]).as_matrix()
            current_axis = rotation[:, 2]
            desired_axis = np.asarray(target_direction, dtype=float)
            norm = np.linalg.norm(desired_axis)
            if norm < 1e-8:
                return 0.0, 0.0, 0.0, 0.0
            desired_axis /= norm

            cross = np.cross(current_axis, desired_axis)
            sine = float(np.linalg.norm(cross))
            cosine = float(np.clip(np.dot(current_axis, desired_axis), -1.0, 1.0))
            angle = math.atan2(sine, cosine)

            if sine < 1e-7:
                if cosine >= 0.0:
                    align_w = np.zeros(3)
                else:
                    axis = np.cross(current_axis, np.array([1.0, 0.0, 0.0]))
                    if np.linalg.norm(axis) < 1e-7:
                        axis = np.cross(current_axis, np.array([0.0, 1.0, 0.0]))
                    axis /= max(np.linalg.norm(axis), 1e-8)
                    align_w = 0.80 * axis * angle
            else:
                align_w = 0.80 * (cross / sine) * angle

            # Null-space wrist_3 centering around nominal angle (1.5708 rad = pi/2)
            # This prevents wrist_3 from drifting toward +/- 2*pi joint limit.
            wrist_3_current = self.joint_positions.get('wrist_3_joint', 1.5708)
            wrist_3_target = 1.5708
            q5_err = wrist_3_target - wrist_3_current
            null_gain = 0.80
            w_null = (null_gain * q5_err) * current_axis

            total_w = align_w + w_null
            return total_w[0], total_w[1], total_w[2], angle
        except Exception:
            return 0.0, 0.0, 0.0, 0.0

    def _tool_target_axis(self, x, y, z=None):
        """Tool orientation vector in base_link.
        Keeps the magnet facing downwards [0, 0, -1] for closer targets,
        with gentle outward tilt as reach increases to prevent elbow singularity (q[2]=0)
        without causing tool body collisions with the conveyor."""
        r = math.hypot(x, y)
        if y < -0.2:
            # Conveyor region: perfectly vertical for r <= 0.80; gentle 5.8 deg tilt for extreme r > 0.80
            if r > 0.80:
                vec = np.array([x, y, -8.0])
                return vec / np.linalg.norm(vec)
            return np.array([0.0, 0.0, -1.0])
        elif y > 0.2:
            # Container region (cargo rover): gentle tilt ensures reachability while keeping tool near-vertical
            if r > 0.78:
                vec = np.array([x, y, -1.60])
                return vec / np.linalg.norm(vec)
            elif r > 0.62:
                vec = np.array([x, y, -2.00])
                return vec / np.linalg.norm(vec)
            return np.array([0.0, 0.0, -1.0])
        else:
            # Hopper (x < -0.5) and eBot deck (x > 0.4): straight down
            return np.array([0.0, 0.0, -1.0])

    # ------------------------------------------------------------------
    # Magnet Control
    # ------------------------------------------------------------------

    def _set_magnet(self, enabled):
        if not enabled:
            self.magnet_holding = False
        if not self.magnet_cli.service_is_ready():
            return

        request = SetBool.Request()
        request.data = bool(enabled)
        future = self.magnet_cli.call_async(request)

        def _on_magnet_done(done_future):
            try:
                response = done_future.result()
                if response.success:
                    self.get_logger().info(f'Magnet set to {enabled}: {response.message}')
            except Exception:
                pass

        future.add_done_callback(_on_magnet_done)

    def _poll_magnet_status(self):
        if not self.magnet_status_cli.service_is_ready() or self.magnet_status_pending:
            return
        self.magnet_status_pending = True
        future = self.magnet_status_cli.call_async(Trigger.Request())

        def _on_status_done(done_future):
            self.magnet_status_pending = False
            try:
                res = done_future.result()
                if res.success and res.message.startswith('holding'):
                    self.magnet_holding = True
                elif res.message.startswith('refused') or res.message == 'off':
                    self.magnet_holding = False
            except Exception:
                pass

        future.add_done_callback(_on_status_done)

    def _container_target(self, ore_name):
        if ore_name == 'ore_package':
            return (HOPPER_XY[0], HOPPER_XY[1], HOPPER_DROP_Z)
        elif 'azurite' in ore_name:
            key = 'azurite'
        elif 'malachite' in ore_name:
            key = 'malachite'
        else:
            key = 'vanadinite'
        x, y = CONTAINER_XY[key]
        return (x, y, self.container_z)

    # ------------------------------------------------------------------
    # State Machine Helpers
    # ------------------------------------------------------------------

    def _find_ore(self, cx, cy):
        self._pub_twist(0.0, 0.0, 0.0)
        if self.transported_count >= TARGET_ITEM_COUNT or len(self.delivered_ores) >= TARGET_ITEM_COUNT:
            self.get_logger().info(
                f'All {TARGET_ITEM_COUNT} items sorted! Task complete.'
            )
            self._stop_commands()
            self.state = 'DONE'
            return

        # Check if ore_package is ready on eBot deck
        package_ready = False
        tx_p, ty_p, tz_p = 0.0, 0.0, 0.0
        if not self.package_delivered and 'ore_package' not in self.delivered_ores:
            try:
                tf_p = self.tf_buffer.lookup_transform(
                    BASE_FRAME, 'ore_package', rclpy.time.Time()
                )
                tx_p = float(tf_p.transform.translation.x)
                ty_p = float(tf_p.transform.translation.y)
                tz_p = float(tf_p.transform.translation.z)
                if 0.45 <= tx_p <= 0.85 and -0.25 <= ty_p <= 0.30:
                    package_ready = True
            except Exception:
                pass

        # If package is available, prioritize picking it so eBot can depart immediately
        if package_ready:
            self.current_ore = 'ore_package'
            self.pick_retries = 0
            self.magnet_on_requested = False
            self.magnet_holding = False
            self.ore_pick_z = 0.254  # Calibrated eBot deck package surface (0.178 deck + 0.076 pkg)

            # Route to package: if coming from container row or hopper, route via clearance
            if cx < -0.2 or cy > 0.1:
                self.target_queue = [
                    (CLEARANCE_WAYPOINT_XY[0], CLEARANCE_WAYPOINT_XY[1], self.safe_z),
                    (tx_p, ty_p, self.safe_z),
                ]
            else:
                self.target_queue = [(tx_p, ty_p, self.safe_z)]

            self.target_x, self.target_y, self.target_z = self.target_queue.pop(0)
            self.state = 'TRANSIT_TO_ORE'
            self.get_logger().info(
                f'Selected ore_package on eBot deck: target XY=({tx_p:.3f}, {ty_p:.3f}), pick Z={self.ore_pick_z:.3f}; approaching.'
            )
            return

        candidates = []
        ores_to_check = [name for name in ALL_POSSIBLE_ORES if name not in self.delivered_ores]
        for ore_name in ores_to_check:
            try:
                transform = self.tf_buffer.lookup_transform(
                    BASE_FRAME, ore_name, rclpy.time.Time()
                )
                tx = float(transform.transform.translation.x)
                ty = float(transform.transform.translation.y)
                tz = float(transform.transform.translation.z)
                # Filter strictly to conveyor belt surface
                if -0.65 <= tx <= 0.40 and -0.98 <= ty <= -0.50 and -0.25 <= tz <= 0.10:
                    priority = 0 if 'azurite' in ore_name else (1 if 'malachite' in ore_name else 2)
                    distance = math.hypot(tx - cx, ty - cy)
                    candidates.append((priority, distance, ore_name, tx, ty, tz))
            except Exception:
                continue

        if not candidates:
            if self.tick % 40 == 0:
                self.get_logger().info(
                    f'Waiting for conveyor ore / package TFs ({self.transported_count}/{TARGET_ITEM_COUNT} delivered)...'
                )
            return

        # Pick by priority (blue first, then green, then orange), then distance
        candidates.sort(key=lambda item: (item[0], item[1]))
        _, _, ore_name, tx, ty, tz = candidates[0]
        self.current_ore = ore_name
        self.pick_retries = 0
        self.magnet_on_requested = False
        self.magnet_holding = False

        top_face_z = tz
        self.ore_pick_z = max(-0.160, top_face_z + self.pickup_z_offset)

        # Plan smooth route to conveyor ore: approach at conveyor clearance altitude (0.20 m)
        conveyor_approach_z = 0.150
        via = (VIA_POINT_XY[0], VIA_POINT_XY[1], self.safe_z)
        if cx < -0.5 and abs(cy) < 0.2:  # Coming from hopper (-0.80, 0.00)
            self.target_queue = [via, (tx, ty, conveyor_approach_z)]
        elif cy > 0.1:  # Returning from container row
            if cx > -0.3:  # Coming from azurite container (-0.0763)
                self.target_queue = [
                    (CONTAINER_XY['malachite'][0], CONTAINER_XY['malachite'][1], self.safe_z),
                    via,
                    (tx, ty, conveyor_approach_z),
                ]
            else:
                self.target_queue = [via, (tx, ty, conveyor_approach_z)]
        else:
            self.target_queue = [(tx, ty, conveyor_approach_z)]

        self.target_x, self.target_y, self.target_z = self.target_queue.pop(0)
        self.state = 'TRANSIT_TO_ORE'
        self.get_logger().info(
            f'Selected {ore_name}: target XY=({tx:.3f}, {ty:.3f}), pick Z={self.ore_pick_z:.3f}; approaching.'
        )

    def _start_container_route(self):
        if self.current_ore == 'ore_package':
            self.target_queue = [
                (CLEARANCE_WAYPOINT_XY[0], CLEARANCE_WAYPOINT_XY[1], self.safe_z),
                (HOPPER_XY[0], HOPPER_XY[1], self.safe_z)
            ]
            self.target_x, self.target_y, self.target_z = self.target_queue.pop(0)
            self.state = 'TRANSIT_TO_CONTAINER'
            self.get_logger().info(
                f'Routing ore_package to hopper via clearance waypoint ({CLEARANCE_WAYPOINT_XY[0]:.3f}, {CLEARANCE_WAYPOINT_XY[1]:.3f}).'
            )
            return

        dest_x, dest_y, _ = self._container_target(self.current_ore)
        via = (VIA_POINT_XY[0], VIA_POINT_XY[1], self.safe_z)
        if 'azurite' in self.current_ore:
            self.target_queue = [
                via,
                (CONTAINER_XY['malachite'][0], CONTAINER_XY['malachite'][1], self.safe_z),
                (dest_x, dest_y, self.safe_z)
            ]
        else:
            self.target_queue = [via, (dest_x, dest_y, self.safe_z)]

        self.target_x, self.target_y, self.target_z = self.target_queue.pop(0)
        self.state = 'TRANSIT_TO_CONTAINER'
        self.get_logger().info(
            f'Routing {self.current_ore} to container ({dest_x:.3f}, {dest_y:.3f}, {self.safe_z:.3f}).'
        )

    # ------------------------------------------------------------------
    # Main Control Loop (20 Hz)
    # ------------------------------------------------------------------

    def _control(self):
        if self.tcp_pose is None or len(self.joint_positions) < 6:
            return

        self.tick += 1
        if self.state != self.previous_state:
            self.get_logger().info(f'State: {self.previous_state} -> {self.state}')
            self.previous_state = self.state

        # Protective stop check & automatic unlock
        if self.arm_status in (20, 21, 22, 23, 90, 91, 92, 93):
            self._stop_commands()
            if not self.fault_reported:
                self.get_logger().error(f'Arm status {self.arm_status}: protective stop triggered. Requesting unlock...')
                self.fault_reported = True
                if self.unlock_cli.service_is_ready():
                    self.unlock_cli.call_async(Trigger.Request())
            return
        elif self.fault_reported and self.arm_status == 0:
            self.get_logger().info('Arm unlocked! Resuming manipulation.')
            self.fault_reported = False

        if self.state in ('DONE', 'FAILED'):
            self._stop_commands()
            return

        cx = float(self.tcp_pose.position.x)
        cy = float(self.tcp_pose.position.y)
        cz = float(self.tcp_pose.position.z)

        # --------------------------------------------------------------
        # 1. INITIAL_LIFT: Pure upward lift from spawn pose
        # --------------------------------------------------------------
        if self.state == 'INITIAL_LIFT':
            z_error = self.safe_z - cz
            if z_error <= 0.010:
                self._pub_twist(0.0, 0.0, 0.0)
                self.state = 'FIND_ORE'
                self.get_logger().info(f'Initial lift reached clearance z={cz:.3f} m. Finding ore.')
            else:
                vz = min(0.12, max(0.03, 0.8 * z_error))
                self._pub_twist(0.0, 0.0, vz)
            return

        # --------------------------------------------------------------
        # 2. FIND_ORE: Match ore TF from perception
        # --------------------------------------------------------------
        if self.state == 'FIND_ORE':
            self._find_ore(cx, cy)
            return

        # --------------------------------------------------------------
        # 3. TRANSIT: Seamless continuous motion through waypoints
        # --------------------------------------------------------------
        if self.state in ('TRANSIT_TO_ORE', 'TRANSIT_TO_CONTAINER'):
            ex = self.target_x - cx
            ey = self.target_y - cy
            ez = self.target_z - cz
            d_xy = math.hypot(ex, ey)

            if self.current_ore == 'ore_package':
                target_axis = np.array([0.0, 0.0, -1.0])
            else:
                target_axis = self._tool_target_axis(self.target_x, self.target_y)
            wx, wy, wz, _ = self._orient_error(target_axis)

            if self.target_queue:
                # Intermediate waypoint: advance when within 0.08m WITHOUT stopping!
                if d_xy < 0.12:
                    self.target_x, self.target_y, self.target_z = self.target_queue.pop(0)
                    self.get_logger().info(
                        f'Waypoint passed -> next target ({self.target_x:.3f}, {self.target_y:.3f}, {self.target_z:.3f})'
                    )
                    ex = self.target_x - cx
                    ey = self.target_y - cy
                    ez = self.target_z - cz
                    d_xy = math.hypot(ex, ey)

                v_mag = min(self.max_linear, max(0.04, 0.8 * d_xy))
                vx = (ex / max(d_xy, 1e-4)) * v_mag
                vy = (ey / max(d_xy, 1e-4)) * v_mag
                vz = max(-0.12, min(0.12, 0.8 * ez))
                self._pub_twist(vx, vy, vz, wx, wy, wz)
            else:
                # Final waypoint: decelerate cleanly as we arrive
                threshold = 0.015 if self.state == 'TRANSIT_TO_ORE' else 0.025
                if d_xy < threshold:
                    self._pub_twist(0.0, 0.0, 0.0)
                    if self.state == 'TRANSIT_TO_ORE':
                        try:
                            tf_latest = self.tf_buffer.lookup_transform(BASE_FRAME, self.current_ore, rclpy.time.Time())
                            self.target_x = float(tf_latest.transform.translation.x)
                            self.target_y = float(tf_latest.transform.translation.y)
                        except Exception:
                            pass
                        self.target_z = self.ore_pick_z
                        self.magnet_on_requested = False
                        self.magnet_holding = False
                        self.state = 'DESCEND_PICK'
                        self.get_logger().info(f'Above {self.current_ore}; descending to pick.')
                    else:
                        drop_z = HOPPER_DROP_Z if self.current_ore == 'ore_package' else self.container_z
                        self.target_z = drop_z
                        self.state = 'DESCEND_DROP'
                        self.get_logger().info(f'Above drop target; descending to drop {self.current_ore}.')
                else:
                    v_mag = min(self.max_linear, max(0.02, 0.8 * d_xy))
                    vx = (ex / max(d_xy, 1e-4)) * v_mag
                    vy = (ey / max(d_xy, 1e-4)) * v_mag
                    vz = max(-0.12, min(0.12, 0.8 * ez))
                    self._pub_twist(vx, vy, vz, wx, wy, wz)
            return

        # --------------------------------------------------------------
        # 4. DESCEND_PICK: Lower gently, activate magnet, latch on contact
        # --------------------------------------------------------------
        if self.state == 'DESCEND_PICK':
            ex = self.target_x - cx
            ey = self.target_y - cy
            ez = self.target_z - cz

            if self.current_ore == 'ore_package':
                target_axis = np.array([0.0, 0.0, -1.0])
            else:
                target_axis = self._tool_target_axis(self.target_x, self.target_y)
            wx, wy, wz, _ = self._orient_error(target_axis)
            vx = max(-0.02, min(0.02, 0.6 * ex))
            vy = max(-0.02, min(0.02, 0.6 * ey))

            # Turn magnet on when within 40 mm above target_z or below z=0.0
            if (cz - self.target_z) < 0.040 or cz < 0.0:
                if not self.magnet_on_requested:
                    self._set_magnet(True)
                    self.magnet_on_requested = True
                self._poll_magnet_status()

            if self.current_ore == 'ore_package':
                latched = self.magnet_holding or (self.force_mag >= 0.85 and cz <= 0.258)
                floor_limit = (cz <= 0.250)
                contact_reached = latched or (cz <= self.target_z - 0.004) or floor_limit
            else:
                latched = self.magnet_holding or (self.force_mag >= 0.85 and cz <= -0.058)
                floor_limit = (cz <= -0.080)
                contact_reached = latched or (cz <= self.target_z - 0.004) or floor_limit

            if contact_reached:
                self._pub_twist(0.0, 0.0, 0.0)
                self.wait_start = self.get_clock().now()
                if not self.magnet_on_requested:
                    self._set_magnet(True)
                    self.magnet_on_requested = True
                self.state = 'MAGNET_ON'
                self.get_logger().info(
                    f'At pickup surface (latched={latched}, force={self.force_mag:.2f} N, z={cz:.3f}); engaging hold.'
                )
            else:
                if cz > self.target_z + 0.04:
                    speed = 0.040
                elif cz > self.target_z + 0.015:
                    speed = 0.020
                else:
                    speed = 0.010
                vz = -speed
                self._pub_twist(vx, vy, vz, wx, wy, wz)
            return

        # --------------------------------------------------------------
        # 5. MAGNET_ON: Brief pause for physics attachment to settle
        # --------------------------------------------------------------
        if self.state == 'MAGNET_ON':
            self._pub_twist(0.0, 0.0, 0.0)
            self._poll_magnet_status()
            elapsed = (self.get_clock().now() - self.wait_start).nanoseconds / 1e9
            if elapsed >= 0.25:
                self.verify_start = None
                self.state = 'LIFT'
            return

        # --------------------------------------------------------------
        # 6. LIFT: Vertical lift with ore to safe clearance altitude
        # --------------------------------------------------------------
        if self.state == 'LIFT':
            r_curr = math.hypot(cx, cy)
            vx = 0.0
            vy = 0.0
            if self.current_ore != 'ore_package' and r_curr > 0.60:
                if cz >= 0.15:
                    # Retract radially towards base once cleared of conveyor rails (cz >= 0.15)
                    # to safely bend elbow away from singularity while climbing to safe_z
                    scale = min(0.06, 0.5 * (r_curr - 0.60))
                    vx = -(cx / r_curr) * scale
                    vy = -(cy / r_curr) * scale

            if self.current_ore == 'ore_package':
                target_axis = np.array([0.0, 0.0, -1.0])
            else:
                target_axis = self._tool_target_axis(cx, cy)
            wx, wy, wz, _ = self._orient_error(target_axis)
            ez = self.safe_z - cz
            if cz >= self.safe_z - 0.012 or ez <= 0.012:
                self._pub_twist(0.0, 0.0, 0.0)
                self.verify_start = None
                self.state = 'VERIFY_GRASP'
            else:
                vz = min(0.14, max(0.04, 0.8 * ez))
                self._pub_twist(vx, vy, vz, wx, wy, wz)
            return

        # --------------------------------------------------------------
        # 7. VERIFY_GRASP: Confirm payload before departing
        # --------------------------------------------------------------
        if self.state == 'VERIFY_GRASP':
            self._pub_twist(0.0, 0.0, 0.0)
            if self.verify_start is None:
                self.verify_start = self.get_clock().now()
                self._poll_magnet_status()

            elapsed = (self.get_clock().now() - self.verify_start).nanoseconds / 1e9
            grasp_thresh = self.min_grasp_force
            if self.force_mag >= grasp_thresh or self.magnet_holding:
                self.get_logger().info(
                    f'✅ Grasp verified for {self.current_ore} on first try '
                    f'(force={self.force_mag:.2f} N, holding={self.magnet_holding}).'
                )
                if self.current_ore == 'ore_package':
                    msg = String()
                    msg.data = 'PACKAGE_LIFTED'
                    self.arm_status_pub.publish(msg)
                    self.get_logger().info(
                        '📢 Published PACKAGE_LIFTED on /arm_handover_status! eBot cleared to return Home.'
                    )

                self.pick_retries = 0
                self.verify_start = None
                self._start_container_route()
                return

            if elapsed >= 0.40:
                if self.pick_retries < self.max_pick_retries:
                    self.pick_retries += 1
                    self.get_logger().warn(
                        f'Grasp not verified (force={self.force_mag:.2f} N). Retry {self.pick_retries}/{self.max_pick_retries}.'
                    )
                    self._set_magnet(False)
                    self.magnet_on_requested = False
                    self.magnet_holding = False
                    self.verify_start = None
                    self.ore_pick_z = max(-0.160, self.ore_pick_z - 0.0050)
                    approach_z = self.safe_z if self.current_ore == 'ore_package' else 0.200
                    try:
                        tf_latest = self.tf_buffer.lookup_transform(BASE_FRAME, self.current_ore, rclpy.time.Time())
                        self.target_x = float(tf_latest.transform.translation.x)
                        self.target_y = float(tf_latest.transform.translation.y)
                    except Exception:
                        pass
                    self.target_queue = [(self.target_x, self.target_y, approach_z)]
                    self.state = 'TRANSIT_TO_ORE'
                else:
                    self.get_logger().error(f'Grasp failed after {self.max_pick_retries} retries.')
                    self._set_magnet(False)
                    self.magnet_on_requested = False
                    self.magnet_holding = False
                    self.verify_start = None
                    if self.current_ore == 'ore_package':
                        self.package_delivered = True
                        self.state = 'FIND_ORE'
                    else:
                        self.state = 'FAILED'
            return

        # --------------------------------------------------------------
        # 8. DESCEND_DROP: Lower gently into container or hopper
        # --------------------------------------------------------------
        if self.state == 'DESCEND_DROP':
            ex = self.target_x - cx
            ey = self.target_y - cy
            drop_target_z = HOPPER_DROP_Z if self.current_ore == 'ore_package' else self.container_z
            ez = drop_target_z - cz
            d_xy = math.hypot(ex, ey)

            target_axis = [0.0, 0.0, -1.0] if self.current_ore == 'ore_package' else self._tool_target_axis(self.target_x, self.target_y)
            wx, wy, wz, _ = self._orient_error(target_axis)
            vx = max(-0.025, min(0.025, 0.6 * ex))
            vy = max(-0.025, min(0.025, 0.6 * ey))

            if (cz <= drop_target_z + 0.010 or abs(ez) < 0.010) and d_xy < 0.025:
                self._stop_commands()
                self.wait_start = self.get_clock().now()
                self._set_magnet(False)
                self.magnet_on_requested = False
                self.magnet_holding = False
                self.state = 'MAGNET_OFF'
                self.get_logger().info(f'At drop target ({cx:.3f}, {cy:.3f}, {cz:.3f} m); gently releasing {self.current_ore}.')
            else:
                speed = max(0.015, min(0.050, 0.8 * abs(ez)))
                vz = -speed
                self._pub_twist(vx, vy, vz, wx, wy, wz)
            return

        # --------------------------------------------------------------
        # 9. MAGNET_OFF: Release payload and pause for release to settle
        # --------------------------------------------------------------
        if self.state == 'MAGNET_OFF':
            self._pub_twist(0.0, 0.0, 0.0)
            elapsed = (self.get_clock().now() - self.wait_start).nanoseconds / 1e9
            if elapsed >= 0.30:
                self.transported_count += 1
                self.delivered_ores.add(self.current_ore)
                if self.current_ore == 'ore_package':
                    self.package_delivered = True
                    self.get_logger().info(
                        f'Dropped ore_package into crusher hopper! Deliveries: {self.transported_count}/{TARGET_ITEM_COUNT}.'
                    )
                else:
                    self.get_logger().info(
                        f'Released {self.current_ore}. Deliveries: {self.transported_count}/{TARGET_ITEM_COUNT}.'
                    )
                if self.transported_count >= TARGET_ITEM_COUNT:
                    self.get_logger().info('🎉 All 5 items sorted successfully (4 conveyor ores + ore package)! Task complete.')
                    self._stop_commands()
                    self.state = 'DONE'
                else:
                    self.state = 'LIFT_FROM_CONTAINER'
            return

        # --------------------------------------------------------------
        # 10. LIFT_FROM_CONTAINER: Ascend cleanly before returning
        # --------------------------------------------------------------
        if self.state == 'LIFT_FROM_CONTAINER':
            target_axis = [0.0, 0.0, -1.0] if self.current_ore == 'ore_package' else self._tool_target_axis(cx, cy)
            wx, wy, wz, _ = self._orient_error(target_axis)
            ez = self.safe_z - cz
            r_curr = math.hypot(cx, cy)
            vx = -0.04 * (cx / r_curr) if r_curr > 0.70 else 0.0
            vy = -0.04 * (cy / r_curr) if r_curr > 0.70 else 0.0
            if ez <= 0.012:
                self._pub_twist(0.0, 0.0, 0.0)
                self.state = 'FIND_ORE'
            else:
                vz = min(0.14, max(0.04, 0.8 * ez))
                self._pub_twist(vx, vy, vz, wx, wy, wz)
            return


def main(args=None):
    rclpy.init(args=args if args is not None else sys.argv)
    node = Task3AManipulation()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if rclpy.ok():
                node._stop_commands()
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
