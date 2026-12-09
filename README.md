# e-Yantra 2026-27 — StrataCobot (SC)

ROS 2 Jazzy workspace for the **e-Yantra Robotics Competition (eYRC 2026-27)**, hosted by **IIT Bombay** (funded by the Ministry of Education, Govt. of India).

## About the Project
The **StrataCobot (SC)** theme models an autonomous planetary mining station in **Gazebo Harmonic** using two robots working together:
- **UR7e Robotic Arm (6-DOF Cobot):** Uses RGB-D perception and an electromagnetic gripper to detect, pick, and sort mineral ores and delivered packages.
- **eBot Mobile Rover:** Uses 2D LiDAR, odometry, and an occupancy map to navigate around rocks, collect an ore package, and deliver it to the arm station.

---

## Stage 1 Tasks Completed (Tasks 1–3)
- **Task 1 — Core Subsystems**
  - **Task 1A (Perception):** Detect `azurite`, `malachite`, and `vanadinite` ores from RGB-D camera frames using HSV segmentation and broadcast their 3D TF poses ([`task1A.py`](src/algorithms/scripts/task1a/task1A.py)).
  - **Task 1B (Arm Control):** Move the UR7e arm through 5 3D waypoints without hitting elbow singularities or protective stops using a staged state machine ([`task1B.py`](src/algorithms/scripts/task1b/task1B.py)).
  - **Task 1C (Rover Navigation):** Follow `/ebot_path` waypoints using `/odom` and `/scan` feedback ([`task1C.py`](src/algorithms/scripts/task1c/task1C.py)).
- **Task 2 — Independent Arm & Rover Missions**
  - **Task 2A (Pick & Sort):** Combine ore perception with continuous Cartesian velocity servoing and magnet control to pick and sort ores into target containers ([`task2A_perception.py`](src/algorithms/scripts/task2a/task2A_perception.py), [`task2A_manipulation.py`](src/algorithms/scripts/task2a/task2A_manipulation.py)).
  - **Task 2B (Autonomous Rover Mission):** Plan shortest collision-free paths from `/map` (distance-transform A* with path smoothing) and drive Home → Ore Drop → Arm → Home via Pure Pursuit while loading the ore package ([`task2B_planning.py`](src/algorithms/scripts/task2b/task2B_planning.py), [`task2B_navigation.py`](src/algorithms/scripts/task2b/task2B_navigation.py)).
- **Task 3 — Full Multi-Robot Integration**
  - **Task 3A (Shared World):** Coordinate the eBot and UR7e arm together in a single simulation so the rover delivers the ore package and the arm sorts both ores and the package ([`task3a/`](src/algorithms/scripts/task3a)).
  - **Task 3B (Noisy Sensors & Unmapped Rocks):** Execute the full coordinated mission under sensor noise and unmapped obstacles ([`task3b/`](src/algorithms/scripts/task3b)).

---

## Demo Videos

| Stage | Description | Preview & Video |
|---|---|---|
| **Task 1B** | UR7e 5-waypoint singularity-free arm motion (4x) | [![Task 1B Demo](demos/task1b_arm_waypoints.jpg)](demos/task1b_arm_waypoints.mp4)<br>[Watch MP4](demos/task1b_arm_waypoints.mp4) |
| **Task 1C** | eBot waypoint path following in Gazebo (2x) | [![Task 1C Demo](demos/task1c_ebot_navigation.jpg)](demos/task1c_ebot_navigation.mp4)<br>[Watch MP4](demos/task1c_ebot_navigation.mp4) |
| **Task 2A** | UR7e ore perception & sorting (6x) | [![Task 2A Demo](demos/task2a_ore_sorting.jpg)](demos/task2a_ore_sorting.mp4)<br>[Watch MP4](demos/task2a_ore_sorting.mp4) |
| **Task 2B** | eBot A* global planning & navigation (3x) | [![Task 2B Demo](demos/task2b_path_planning.jpg)](demos/task2b_path_planning.mp4)<br>[Watch MP4](demos/task2b_path_planning.mp4) |
| **Task 3A** | Coordinated eBot + UR7e mission (8x) | [![Task 3A Demo](demos/task3a_multi_robot.jpg)](demos/task3a_multi_robot.mp4)<br>[Watch MP4](demos/task3a_multi_robot.mp4) |
| **Task 3B** | Full mission under sensor noise & unmapped rocks (10x) | [![Task 3B Demo](demos/task3b_multi_robot_eval.jpg)](demos/task3b_multi_robot_eval.mp4)<br>[Watch MP4](demos/task3b_multi_robot_eval.mp4) |

---

## Workspace Setup & Build

**Prerequisites:** Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic.

```bash
git clone git@github.com:TejasRaut15k/E-yantra.git ~/ros2_ws
cd ~/ros2_ws/src
./requirements.sh
cd ~/ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
```

---

## Reproduction (Task 3)

### Task 3A
1. Launch the world:
   ```bash
   ros2 launch eyantra_kepler_colony task3a.launch.py
   ```
2. Run the four nodes in sourced terminals:
   ```bash
   ros2 run algorithms task3A_perception.py
   ros2 run algorithms task3A_manipulation.py
   ros2 run algorithms task3A_planning.py
   ros2 run algorithms task3A_navigation.py
   ```

### Task 3B
1. Launch the world:
   ```bash
   ros2 launch eyantra_kepler_colony task3b.launch.py
   ```
2. Run the four nodes in sourced terminals:
   ```bash
   ros2 run algorithms task3B_perception.py
   ros2 run algorithms task3B_manipulation.py
   ros2 run algorithms task3B_planning.py
   ros2 run algorithms task3B_navigation.py
   ```

For evaluator usage (`eyrc-sc-evaluator`) and submission packaging, see [src/README.md](src/README.md).

---

## Team & Acknowledgments
- **Team ID:** `#5466`
- **Competition:** e-Yantra Robotics Competition (eYRC 2026-27), IIT Bombay

## License
Licensed under the [Apache License 2.0](LICENSE) (matching the upstream e-Yantra ROS 2 packages; `src/ur_description` includes its upstream BSD-3-Clause notice in [src/ur_description/LICENSE](src/ur_description/LICENSE)).
