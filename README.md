# Thymio autonomous navigation — EPFL MICRO-452 *Basics of Mobile Robotics*

Team project (4 members, Group 17) for the *Basics of Mobile Robotics* course at EPFL (Autumn 2026). A Thymio robot
reaches a goal anywhere on an arena seen by an overhead webcam: it goes around the black obstacles of the map, avoids
physical obstacles placed on its way during the run, and gets back on track when it is moved by hand (kidnapping) or
when the camera is hidden.

- **Vision:** ArUco markers locate the arena, the robot and the goal; the obstacle map is built from the camera image.
- **Global navigation:** visibility graph and A* for the shortest path.
- **Filtering:** extended Kalman filter fusing the camera pose with the wheel odometry, with noise measured on the robot.
- **Motion control:** proportional heading controller that drives in arcs.
- **Local navigation:** proximity-sensor avoidance of a known cylinder, with turns on the spot and straight lines, then
  back onto the path.
- **Finite-state machine** coordinating everything, with a live window showing the map, the path and the filter.

**My contribution:** the **local navigation** (detection with the proximity sensors calibrated on the robot, centre
estimation, planning and driving the path around the obstacle, map-aware side choice, kidnapping detection with the
ground sensors, plus its simulator and tests) and the **communication with the robot** (`tdmclient`, event-driven
motor driver with a safety watchdog).

## Project Report

The complete project documentation, including the system architecture,
algorithms, implementation and experimental results, is available in the
**[project report (Group_T17_report.ipynb)](Group_T17_report.ipynb)**.

## Team

| Member | Main contributions |
|---|---|
| Alexandre Mattheus Sampaio | Vision, testing |
| Amine Ben Salem | Local navigation, robot communication |
| Baptiste Bernard Bouilhol | Filtering, project organization, live view, testing |
| Gabin Mayer | Global navigation, FSM, motion control |

## Structure

```
.
├── Group_T17_report.ipynb  # project report (deliverable)
├── main.py               # runs the whole project
├── requirements.txt
├── src/
│   ├── vision/
│   ├── global_navigation/
│   ├── local_navigation/
│   ├── filtering/
│   ├── motion_control/
│   ├── fsm/
│   ├── robot/
│   ├── live_view.py
│   └── filter_panel.py
├── notebooks/            # experiments, calibration, tests
├── data/                 # sample images, measurements
└── docs/                 # images and notes for the report
```

## Setup

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Running the project

Connect the Thymio and the webcam, then run:

```bash
python main.py
```

For detailed operating instructions, refer to the
[project report](Group_T17_report.ipynb).

## Deadline

Submission: **Sunday 6 December 2026, 19:00**.