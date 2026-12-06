# Basics of Mobile Robotics — Group 17

Thymio project for **MICRO-452 Basics of Mobile Robotics** (EPFL, Autumn 2026).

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