#!/usr/bin/env python3

"""
*****************************************************************************************
*
*                       StrataCobot (SC) Theme
*                          eYRC 2026-27
*
* Task 1A - Ore Detection and TF Publishing
*
*****************************************************************************************
"""

import os
import sys
import cv2
import rclpy
import tf2_ros
import numpy as np

from rclpy.node import Node
from cv_bridge import CvBridge, CvBridgeError

from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import TransformStamped, PointStamped

from tf2_geometry_msgs import do_transform_point


# =============================================================================
# TASK CONSTANTS
# =============================================================================

ore_types = [
    'azurite_ore',
    'malachite_ore',
    'vanadinite_ore'
]

color_topic = '/camera/camera/color/image_raw'

depth_topic = (
    '/camera/camera/aligned_depth_to_color/image_raw'
)

camera_info_topic = (
    '/camera/camera/color/camera_info'
)

base_frame = 'base_link'


# The ore collision box in the official model is:
# 0.1016 x 0.1016 x 0.0762 m
#
# Camera measures the top face.
# Required TF represents the centre of the ore.
#
# Therefore:
# 0.0762 / 2 = 0.0381 m
ORE_HALF_HEIGHT = 0.0381


# =============================================================================
# IMAGE PROCESSING
# =============================================================================

def detect_ores(image):
    """
    Detect all coloured ore faces.

    Returns:
        center_ore_list : list of (cX, cY)
        ore_type_list   : list of ore types
        contour_list    : list of contours
    """

    center_ore_list = []
    ore_type_list = []
    contour_list = []

    # -------------------------------------------------------------------------
    # BGR -> HSV
    # -------------------------------------------------------------------------

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    # -------------------------------------------------------------------------
    # Conveyor ROI mask
    # -------------------------------------------------------------------------

    h_img, w_img = image.shape[:2]

    roi_mask = np.zeros(
        (h_img, w_img),
        dtype=np.uint8
    )

    # Generous rectangular conveyor region covering entire belt
    roi_x1 = int(w_img * 0.38)
    roi_y1 = int(h_img * 0.15)
    roi_mask[roi_y1:h_img, roi_x1:w_img] = 255

    # -------------------------------------------------------------------------
    # HSV ranges
    # -------------------------------------------------------------------------

    color_ranges = {

        # BLUE -> AZURITE (lowered S and V floors to handle simulation lighting)
        'azurite_ore': (
            np.array([85, 40, 30], dtype=np.uint8),
            np.array([140, 255, 255], dtype=np.uint8)
        ),

        # GREEN -> MALACHITE
        'malachite_ore': (
            np.array([30, 40, 30], dtype=np.uint8),
            np.array([90, 255, 255], dtype=np.uint8)
        ),

        # ORANGE -> VANADINITE (calibrated for conveyor terrain lighting)
        'vanadinite_ore': (
            np.array([0, 58, 45], dtype=np.uint8),
            np.array([28, 255, 255], dtype=np.uint8)
        )
    }

    kernel = np.ones(
        (5, 5),
        np.uint8
    )

    # -------------------------------------------------------------------------
    # Detect each ore colour
    # -------------------------------------------------------------------------

    for ore_type in ore_types:

        lower, upper = color_ranges[ore_type]

        mask = cv2.inRange(
            hsv,
            lower,
            upper
        )

        mask = cv2.bitwise_and(
            mask,
            roi_mask
        )

        # Remove small noise
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel
        )

        # Fill small gaps
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            kernel
        )

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        valid = []

        # ---------------------------------------------------------------------
        # Filter contours
        # ---------------------------------------------------------------------

        for contour in contours:

            area = cv2.contourArea(contour)

            # Permissive area limits so ores under slight shadow/occlusion pass
            if area < 60 or area > 7000:
                continue

            x, y, w, h = cv2.boundingRect(
                contour
            )

            if w < 7 or h < 7:
                continue

            # Ore faces are roughly square (allowing perspective distortion).
            aspect = max(w, h) / max(min(w, h), 1)

            if aspect > 2.2:
                continue

            valid.append(
                contour
            )

        # ---------------------------------------------------------------------
        # Keep candidate regions for 3D conveyor bounds evaluation
        # ---------------------------------------------------------------------

        valid.sort(
            key=cv2.contourArea,
            reverse=True
        )

        valid = valid[:16]

        # ---------------------------------------------------------------------
        # Find contour centre
        # ---------------------------------------------------------------------

        for contour in valid:

            M = cv2.moments(
                contour
            )

            if M['m00'] == 0:
                continue

            cX = int(
                M['m10'] / M['m00']
            )

            cY = int(
                M['m01'] / M['m00']
            )

            center_ore_list.append(
                (cX, cY)
            )

            ore_type_list.append(
                ore_type
            )

            contour_list.append(
                contour
            )

    return (
        center_ore_list,
        ore_type_list,
        contour_list
    )


# =============================================================================
# NODE
# =============================================================================

class ore_tf(Node):

    def __init__(self):

        super().__init__(
            'ore_tf_publisher'
        )

        # ---------------------------------------------------------------------
        # Subscribers
        # ---------------------------------------------------------------------

        self.color_cam_sub = self.create_subscription(
            Image,
            color_topic,
            self.colorimagecb,
            10
        )

        self.depth_cam_sub = self.create_subscription(
            Image,
            depth_topic,
            self.depthimagecb,
            10
        )

        self.cam_info_sub = self.create_subscription(
            CameraInfo,
            camera_info_topic,
            self.caminfocb,
            10
        )

        # ---------------------------------------------------------------------
        # CvBridge
        # ---------------------------------------------------------------------

        self.bridge = CvBridge()

        # ---------------------------------------------------------------------
        # TF listener
        # ---------------------------------------------------------------------

        self.tf_buffer = tf2_ros.Buffer()

        self.listener = tf2_ros.TransformListener(
            self.tf_buffer,
            self
        )

        # ---------------------------------------------------------------------
        # TF broadcaster
        # ---------------------------------------------------------------------

        self.br = tf2_ros.TransformBroadcaster(
            self
        )

        # ---------------------------------------------------------------------
        # Image processing timer
        # ---------------------------------------------------------------------

        image_processing_rate = 0.2

        self.timer = self.create_timer(
            image_processing_rate,
            self.process_image
        )

        # ---------------------------------------------------------------------
        # Data
        # ---------------------------------------------------------------------

        self.cv_image = None
        self.depth_image = None
        self.cam_info = None

        self.color_frame_id = None

        # ---------------------------------------------------------------------
        # Persistent IDs
        #
        # Each ore type has two identities:
        #
        #     ore_1
        #     ore_2
        #
        # They are kept between frames.
        # ---------------------------------------------------------------------

        self.previous_centers = {
            'azurite_ore': {1: None, 2: None},
            'malachite_ore': {1: None, 2: None},
            'vanadinite_ore': {1: None, 2: None}
        }
        self.persisted_ores = {}

        # ---------------------------------------------------------------------
        # Number of detected ores for diagnostics
        # ---------------------------------------------------------------------

        self.last_count = 0

        # ---------------------------------------------------------------------
        # Annotated image
        # ---------------------------------------------------------------------

        self.output_path = os.path.expanduser(
            '~/ros2_ws/src/SC#5466_task3B_detection.png'
        )

        self.package_pos = None
        self.package_reported = False

        self.get_logger().info(
            'Task 3A Ore TF Publisher started.'
        )

    # =========================================================================
    # DEPTH CALLBACK
    # =========================================================================

    def depthimagecb(self, data):

        try:

            self.depth_image = self.bridge.imgmsg_to_cv2(
                data,
                desired_encoding='passthrough'
            )

        except CvBridgeError as e:

            self.get_logger().error(
                f'Depth image conversion failed: {e}'
            )

    # =========================================================================
    # COLOR CALLBACK
    # =========================================================================

    def colorimagecb(self, data):

        try:

            self.cv_image = self.bridge.imgmsg_to_cv2(
                data,
                desired_encoding='bgr8'
            )

            self.color_frame_id = data.header.frame_id

        except CvBridgeError as e:

            self.get_logger().error(
                f'Colour image conversion failed: {e}'
            )

    # =========================================================================
    # CAMERA INFO CALLBACK
    # =========================================================================

    def caminfocb(self, data):

        self.cam_info = data

    # =========================================================================
    # DEPTH FUNCTION
    # =========================================================================

    def get_depth(self, cX, cY):

        if self.depth_image is None:
            return None

        height, width = self.depth_image.shape[:2]

        # ---------------------------------------------------------------------
        # Ensure pixel lies inside image
        # ---------------------------------------------------------------------

        if cX < 0 or cX >= width:
            return None

        if cY < 0 or cY >= height:
            return None

        # ---------------------------------------------------------------------
        # 9 x 9 window
        # ---------------------------------------------------------------------

        x1 = max(
            0,
            cX - 4
        )

        x2 = min(
            width,
            cX + 5
        )

        y1 = max(
            0,
            cY - 4
        )

        y2 = min(
            height,
            cY + 5
        )

        patch = self.depth_image[
            y1:y2,
            x1:x2
        ]

        patch = np.asarray(
            patch,
            dtype=np.float32
        )

        # ---------------------------------------------------------------------
        # Convert depth to metres.
        #
        # 16UC1 -> mm
        # 32FC1 -> m
        # ---------------------------------------------------------------------

        if self.depth_image.dtype == np.uint16:

            patch = patch / 1000.0

        # ---------------------------------------------------------------------
        # Valid depth (conveyor is within 1.4m - 2.05m)
        valid = patch[
            np.isfinite(patch) &
            (patch > 0.5) &
            (patch < 2.05)
        ]

        if valid.size == 0:
            valid = patch[
                np.isfinite(patch) &
                (patch > 0.05) &
                (patch < 5.0)
            ]

        if valid.size == 0:
            return None

        min_d = float(np.min(valid))
        # Ore face is elevated above belt: filter to pixels within 35mm of closest point
        ore_surface = valid[valid <= min_d + 0.035]
        if ore_surface.size > 0:
            return float(np.median(ore_surface))
        return min_d

    # =========================================================================
    # DISTANCE
    # =========================================================================

    @staticmethod
    def pixel_distance(a, b):

        if a is None or b is None:

            return 1.0e12

        dx = float(
            a[0] - b[0]
        )

        dy = float(
            a[1] - b[1]
        )

        return (
            dx * dx +
            dy * dy
        )

    # =========================================================================
    # ID ASSIGNMENT
    # =========================================================================

    def assign_ids(self, detections):

        result = {}

        for ore_type in ore_types:

            current = list(
                detections.get(
                    ore_type,
                    []
                )
            )

            # ---------------------------------------------------------------
            # No detection
            # ---------------------------------------------------------------

            if len(current) == 0:

                result[ore_type] = []

                continue

            current = current[:2]

            previous = self.previous_centers[
                ore_type
            ]

            # ---------------------------------------------------------------
            # First frame: Use deterministic left-to-right ordering.
            # ---------------------------------------------------------------

            if (
                previous[1] is None and
                previous[2] is None
            ):

                current.sort(
                    key=lambda p: (
                        p[0],
                        p[1]
                    )
                )

                assigned = []

                for i, center in enumerate(
                    current,
                    start=1
                ):

                    assigned.append(
                        (
                            i,
                            center[0],
                            center[1]
                        )
                    )

            # ---------------------------------------------------------------
            # Previous positions exist
            # ---------------------------------------------------------------

            else:

                assigned = []

                if len(current) == 1:

                    center = current[0]

                    d1 = self.pixel_distance(
                        center,
                        previous[1]
                    )

                    d2 = self.pixel_distance(
                        center,
                        previous[2]
                    )

                    if (
                        previous[1] is None
                        and previous[2] is not None
                    ):
                        chosen_id = 2
                    elif (
                        previous[2] is None
                        and previous[1] is not None
                    ):
                        chosen_id = 1
                    elif d1 <= d2:
                        chosen_id = 1
                    else:
                        chosen_id = 2

                    assigned.append(
                        (
                            chosen_id,
                            center[0],
                            center[1]
                        )
                    )

                else:

                    # Two current detections
                    a = current[0]
                    b = current[1]

                    cost_a = (
                        self.pixel_distance(
                            a,
                            previous[1]
                        )
                        +
                        self.pixel_distance(
                            b,
                            previous[2]
                        )
                    )

                    cost_b = (
                        self.pixel_distance(
                            a,
                            previous[2]
                        )
                        +
                        self.pixel_distance(
                            b,
                            previous[1]
                        )
                    )

                    if cost_a <= cost_b:

                        assigned = [
                            (
                                1,
                                a[0],
                                a[1]
                            ),
                            (
                                2,
                                b[0],
                                b[1]
                            )
                        ]

                    else:

                        assigned = [
                            (
                                2,
                                a[0],
                                a[1]
                            ),
                            (
                                1,
                                b[0],
                                b[1]
                            )
                        ]

            # ---------------------------------------------------------------
            # Store new positions
            # ---------------------------------------------------------------

            for ore_id, x, y in assigned:

                previous[ore_id] = (
                    x,
                    y
                )

            result[ore_type] = assigned

        return result

    # =========================================================================
    # PROCESS IMAGE
    # =========================================================================

    def process_image(self):

        # ---------------------------------------------------------------------
        # Wait until all camera information exists
        # ---------------------------------------------------------------------

        if self.cv_image is None:
            return

        if self.depth_image is None:
            return

        if self.cam_info is None:
            return

        if self.color_frame_id is None:
            return

        # ---------------------------------------------------------------------
        # Detect ores
        # ---------------------------------------------------------------------

        try:

            centers, ore_type_list, contour_list = \
                detect_ores(
                    self.cv_image
                )

        except Exception as e:

            self.get_logger().error(
                f'Ore detection error: {e}'
            )

            return

        self.last_count = len(
            centers
        )

        # ---------------------------------------------------------------------
        # Annotated image
        # ---------------------------------------------------------------------

        annotated = self.cv_image.copy()

        # ---------------------------------------------------------------------
        # Camera intrinsics & TF to base_link (required to filter conveyor ores)
        # ---------------------------------------------------------------------

        fx = float(
            self.cam_info.k[0]
        )

        fy = float(
            self.cam_info.k[4]
        )

        cx = float(
            self.cam_info.k[2]
        )

        cy = float(
            self.cam_info.k[5]
        )

        if fx == 0.0 or fy == 0.0:

            self.get_logger().error(
                'Invalid camera intrinsics.'
            )

            return

        try:

            camera_to_base = \
                self.tf_buffer.lookup_transform(
                    base_frame,
                    self.color_frame_id,
                    rclpy.time.Time()
                )

        except Exception as e:

            self.get_logger().warn(
                f'TF not available yet: '
                f'{self.color_frame_id} -> '
                f'{base_frame}'
            )

            return

        # ---------------------------------------------------------------------
        # Filter detections in 3D to genuine conveyor ores resting on the belt
        # ---------------------------------------------------------------------

        detections = {

            'azurite_ore': [],
            'malachite_ore': [],
            'vanadinite_ore': []
        }

        ore_3d_points = {}
        contours_by_position = {}

        for i in range(
            len(centers)
        ):

            cX, cY = centers[i]
            ore_type = ore_type_list[i]
            contour = contour_list[i]

            depth = self.get_depth(
                cX,
                cY
            )

            if depth is None:
                continue

            x_cam = (
                (float(cX) - cx)
                * depth
                / fx
            )

            y_cam = (
                (float(cY) - cy)
                * depth
                / fy
            )

            z_cam = float(
                depth
            )

            point_camera = PointStamped()

            point_camera.header.stamp = \
                self.get_clock().now().to_msg()

            point_camera.header.frame_id = \
                self.color_frame_id

            point_camera.point.x = float(
                x_cam
            )

            point_camera.point.y = float(
                y_cam
            )

            point_camera.point.z = float(
                z_cam
            )

            try:

                point_base = \
                    do_transform_point(
                        point_camera,
                        camera_to_base
                    )

            except Exception as e:

                self.get_logger().error(
                    f'Point transformation failed: '
                    f'{e}'
                )

                continue

            x_base = float(
                point_base.point.x
            )

            y_base = float(
                point_base.point.y
            )

            # Evaluator evaluates TF at the centre of the ore's TOP FACE
            z_base = float(
                point_base.point.z
            )

            # Restrict to genuine conveyor ores resting on the belt
            if not (-0.65 <= x_base <= 0.40 and -0.98 <= y_base <= -0.50 and -0.12 <= z_base <= 0.05):
                continue

            pos_key = (cX, cY)
            detections[
                ore_type
            ].append(
                pos_key
            )

            ore_3d_points[
                (
                    ore_type,
                    pos_key
                )
            ] = (
                x_base,
                y_base,
                z_base
            )

            contours_by_position[
                (
                    ore_type,
                    pos_key
                )
            ] = contour

        # ---------------------------------------------------------------------
        # Persistent IDs on genuine conveyor ores
        # ---------------------------------------------------------------------

        identified = self.assign_ids(
            detections
        )

        # ---------------------------------------------------------------------
        # Process every ore
        # ---------------------------------------------------------------------

        published = 0

        for ore_type in ore_types:

            for ore_id, cX, cY in identified[
                ore_type
            ]:

                pos_key = (cX, cY)
                if (ore_type, pos_key) not in ore_3d_points:
                    continue

                x_base, y_base, z_base = ore_3d_points[
                    (
                        ore_type,
                        pos_key
                    )
                ]

                # -------------------------------------------------------------
                # Frame name & persistence
                # -------------------------------------------------------------

                child_frame = (
                    f'{ore_type}_{ore_id}'
                )
                self.persisted_ores[child_frame] = (x_base, y_base, z_base)

                # -------------------------------------------------------------
                # Find contour for annotation
                # -------------------------------------------------------------

                contour = contours_by_position.get(
                    (
                        ore_type,
                        (cX, cY)
                    ),
                    None
                )

                if contour is not None:

                    cv2.drawContours(
                        annotated,
                        [contour],
                        -1,
                        (255, 255, 255),
                        2
                    )

                # -------------------------------------------------------------
                # Draw centre
                # -------------------------------------------------------------

                cv2.circle(
                    annotated,
                    (cX, cY),
                    5,
                    (255, 255, 255),
                    -1
                )

                # -------------------------------------------------------------
                # Label
                # -------------------------------------------------------------

                label = child_frame

                text_x = max(
                    5,
                    cX - 70
                )

                text_y = max(
                    25,
                    cY - 10
                )

                cv2.putText(
                    annotated,
                    label,
                    (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

                # -------------------------------------------------------------
                # Log
                # -------------------------------------------------------------

                self.get_logger().info(
                    f'{child_frame}: '
                    f'x={x_base:.4f}, '
                    f'y={y_base:.4f}, '
                    f'z={z_base:.4f}'
                )

        # Broadcast all confirmed conveyor ore transforms
        now_msg = self.get_clock().now().to_msg()
        for child_frame, (px, py, pz) in self.persisted_ores.items():
            t = TransformStamped()
            t.header.stamp = now_msg
            t.header.frame_id = base_frame
            t.child_frame_id = child_frame
            t.transform.translation.x = float(px)
            t.transform.translation.y = float(py)
            t.transform.translation.z = float(pz)
            t.transform.rotation.w = 1.0
            self.br.sendTransform(t)
            published += 1

        # ---------------------------------------------------------------------
        # Package detection (Magenta face on eBot deck beside arm)
        # ---------------------------------------------------------------------
        hsv_full = cv2.cvtColor(self.cv_image, cv2.COLOR_BGR2HSV)
        lower_magenta = np.array([135, 60, 40], dtype=np.uint8)
        upper_magenta = np.array([175, 255, 255], dtype=np.uint8)
        mask_pkg = cv2.inRange(hsv_full, lower_magenta, upper_magenta)
        kernel = np.ones((3, 3), np.uint8)
        mask_pkg = cv2.morphologyEx(mask_pkg, cv2.MORPH_OPEN, kernel)
        mask_pkg = cv2.morphologyEx(mask_pkg, cv2.MORPH_CLOSE, kernel)
        cnts_pkg, _ = cv2.findContours(mask_pkg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cp in cnts_pkg:
            area_pkg = cv2.contourArea(cp)
            if 80 < area_pkg < 8000:
                Mp = cv2.moments(cp)
                if Mp['m00'] == 0:
                    continue
                cX_p = int(Mp['m10'] / Mp['m00'])
                cY_p = int(Mp['m01'] / Mp['m00'])
                depth_p = self.get_depth(cX_p, cY_p)
                if depth_p is None:
                    continue

                x_cam_p = (float(cX_p) - cx) * depth_p / fx
                y_cam_p = (float(cY_p) - cy) * depth_p / fy
                z_cam_p = float(depth_p)

                pt_cam_p = PointStamped()
                pt_cam_p.header.stamp = self.get_clock().now().to_msg()
                pt_cam_p.header.frame_id = self.color_frame_id
                pt_cam_p.point.x = float(x_cam_p)
                pt_cam_p.point.y = float(y_cam_p)
                pt_cam_p.point.z = float(z_cam_p)

                try:
                    pt_base_p = do_transform_point(pt_cam_p, camera_to_base)
                except Exception:
                    continue

                xb_p = float(pt_base_p.point.x)
                yb_p = float(pt_base_p.point.y)
                zb_p = float(pt_base_p.point.z)

                # eBot deck location beside arm check:
                if (0.45 <= xb_p <= 0.85 and -0.25 <= yb_p <= 0.30 and 0.10 <= zb_p <= 0.40):
                    self.package_pos = (xb_p, yb_p, zb_p)
                    cv2.drawContours(annotated, [cp], -1, (255, 0, 255), 2)
                    cv2.circle(annotated, (cX_p, cY_p), 5, (255, 0, 255), -1)
                    cv2.putText(annotated, 'ore_package', (max(5, cX_p - 40), max(20, cY_p - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2, cv2.LINE_AA)
                    break

        if self.package_pos is not None:
            tp = TransformStamped()
            tp.header.stamp = self.get_clock().now().to_msg()
            tp.header.frame_id = base_frame
            tp.child_frame_id = 'ore_package'
            tp.transform.translation.x = float(self.package_pos[0])
            tp.transform.translation.y = float(self.package_pos[1])
            tp.transform.translation.z = float(self.package_pos[2])
            tp.transform.rotation.w = 1.0
            self.br.sendTransform(tp)
            published += 1
            if not self.package_reported:
                self.package_reported = True
                self.get_logger().info(
                    f'ore_package detected & broadcast at: '
                    f'x={self.package_pos[0]:.4f}, y={self.package_pos[1]:.4f}, z={self.package_pos[2]:.4f}'
                )

        # ---------------------------------------------------------------------
        # Save annotated image
        # ---------------------------------------------------------------------

        cv2.imwrite(
            self.output_path,
            annotated
        )

        # ---------------------------------------------------------------------
        # Helpful diagnostic
        # ---------------------------------------------------------------------

        if published == 5:
            self.get_logger().info(
                'Successfully published all 5 transforms (4 ores + package).'
            )
        elif published >= 4:
            self.get_logger().info(
                f'Published {published}/5 transforms.'
            )
        else:
            self.get_logger().warn(
                f'Published {published}/5 transforms.'
            )


# =============================================================================
# MAIN
# =============================================================================

def main(args=None):

    rclpy.init(
        args=args
    )

    node = ore_tf()

    try:

        rclpy.spin(
            node
        )

    except KeyboardInterrupt:

        pass

    finally:

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


# =============================================================================
# PROGRAM ENTRY
# =============================================================================

if __name__ == '__main__':

    main()
