<div align="center">

# CRUISE: Uncertainty-Aware Active Perception for LiDAR Vehicle Tracking

**Thomas Istvan**

*Affiliation*

[Project Proposal](project%20proposal.md) · [Code](https://github.com/thomasj2026/CRUISE) · CARLA 0.9.16

</div>

---

## Abstract

Autonomous vehicles rely on noisy, intermittent LiDAR detections to track nearby traffic, but
they usually treat their own motion as independent of perception quality. We study whether
an ego vehicle can **improve its tracking of a lead vehicle by adapting its own speed to the
uncertainty of its state estimate**. CRUISE is a reproducible CARLA testbed with
LiDAR-based vehicle detection, configurable sensing degradation (field of view, range, dropout,
noise), and a Kalman filter that estimates the target's state and covariance. It also includes an
evaluation pipeline that scores the tracker against simulator ground truth, which never reaches
perception, tracking or control. We compare a passive waypoint-following baseline with an
uncertainty-aware controller that uses the estimation covariance as a feedback signal, and we
report tracking error, uncertainty, detection availability and safety outcomes across matched
scenarios.

## Research Question

> Can uncertainty-aware ego-vehicle control reduce target-tracking error compared with
> conventional waypoint following under noisy and intermittent LiDAR observations?

**Hypothesis.** When ego motion changes observation quality, the proposed controller reduces
tracking error and/or uncertainty relative to a passive baseline without violating safety
constraints.

## Method

```
 LiDAR sweep ──► Perception ──► z_t ──► Tracking (KF / EKF) ──► x̂_t, P_t ──► Safety + Control ──► ego speed
                    ▲                                                                   │
                    └─────────────────── observation quality depends on ego motion ─────┘

 CARLA ground truth ──► Evaluation only (RMSE, NEES/NIS, availability, safety)
```

### 1. LiDAR Perception (`av/perception.py`)
Each sweep is turned into a measurement of one target vehicle:
- **Detect:** remove ground and ego points, cluster on a bird's-eye-view grid, merge fragments,
  fit an L-shaped box and keep vehicle-sized clusters. The reported point is the centre of the
  target's nearest end face (its rear bumper). That face is observed directly, so the point does
  not depend on estimating the vehicle's length.
- **Degrade (controlled variable):** limited field of view or range, random dropout, and
  additional Gaussian position noise.
- **Associate:** lock on to the nearest vehicle ahead, then follow it by gated nearest neighbour
  using the tracker's predicted covariance.

### 2. State Estimation (`av/tracking.py`)
Two interchangeable filters, both reporting `[x, y, vx, vy]` with covariance `P`:
- **CTRV EKF** (default): state `[x, y, v, ψ, ω]`, predicted along arcs. The covariance is
  propagated with the model Jacobian, and the heading prior comes from the HD-map lane direction.
- **CV KF:** linear constant-velocity model `[x, y, vx, vy]`, used as a comparison.

The measurement noise `R` follows the LiDAR error geometry: it is small along the line of sight
and grows with range across it. Missed detections cause prediction-only steps, so `P` grows.
A χ² innovation gate rejects outliers.

### 3. Uncertainty-Aware Control *(in progress)*
A longitudinal feedback controller selects safe ego speed adjustments from the estimate `x̂_t`
and its uncertainty, such as `trace(P_pos)` and the time since the last update. A safety layer
constrains it. Constrained trajectory adjustments are a possible extension.

### 4. Evaluation (`av/evaluation.py`)
Every tick, the measurement and the estimate are logged against CARLA ground truth.
Ground truth is used **only** for evaluation.

## Experimental Setup

| | Baseline | Proposed |
|---|---|---|
| Perception + tracking | LiDAR + KF/EKF | LiDAR + KF/EKF (identical) |
| Ego motion | Waypoint follower (pure pursuit + PID) | Uncertainty-aware speed control |

- **Simulator:** CARLA 0.9.16, synchronous mode at 20 Hz, Town03 by default, 32-channel LiDAR
  with a 50 m range.
- **Scenarios:** straight-road following, junctions and turns, and partial occlusion, each at
  several measurement-noise, field-of-view and dropout levels. Trials are repeated with fixed
  seeds.
- **Metrics:** position and velocity RMSE, mean `trace(P)`, filter consistency (NEES/NIS),
  detection availability, route deviation, control effort, and safety outcomes (collisions,
  minimum gap).

## Results

*Results will be added as the experiments are completed.*

| Scenario | Method | Pos. RMSE (m) | Vel. RMSE (m/s) | mean tr(P) | Availability | Collisions |
|---|---|---|---|---|---|---|
| Straight | Baseline | – | – | – | – | – |
| Straight | Proposed | – | – | – | – | – |
| Occlusion | Baseline | – | – | – | – | – |
| Occlusion | Proposed | – | – | – | – | – |

## Installation

Requires CARLA 0.9.16 (Ubuntu or Windows) and Python 3.8+.

```bash
git clone https://github.com/thomasj2026/CRUISE.git
cd CRUISE
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                        # the carla package must match the server version
```

Start the simulator in a separate terminal:

```bash
./CarlaUE4.sh -quality-level=Low                       # Windows: CarlaUE4.exe -quality-level=Low
```

## Reproducing the Experiments

**Baseline** (lead vehicle + LiDAR perception + tracking, logged against ground truth):

```bash
python run.py --agent lidar_tracking
python run.py --agent lidar_tracking --town Town05 --steps 1000 --no-display   # headless, faster
```

Each run writes `runs/<timestamp>/perception.csv`. If `shadow_trackers` is set,
`perception_<model>.csv` files are written next to it, so filters can be compared on identical
LiDAR sweeps.

**Degraded-sensing conditions:** copy the config, uncomment the `lidar_tracking` block, and set
the degradation parameters:

```bash
mkdir -p experiments && cp config.yaml experiments/noisy.yaml
#   perception.degradation: {fov_deg: 120, dropout_prob: 0.2, position_std: 0.3}
python run.py --config experiments/noisy.yaml
```

**Visualization:** set `display.sensor: lidar` to see detections (yellow), the measurement
(green), the estimate with its 2σ circle (cyan) and the true target (red) in a bird's-eye view.
Press ESC to stop. Actors are cleaned up and server settings restored on exit.

## Repository Structure

```
CRUISE/
├── config.yaml          # world, ego, sensors, agent and experiment parameters
├── run.py               # main loop: observe → agent → control → tick
├── requirements.txt
└── av/
    ├── env.py           # CARLA connection, sync mode, spawning, reset/step/close
    ├── sensors.py       # sensor registry + converters (raw CARLA data → numpy)
    ├── agents.py        # agents: idle, autopilot, waypoint_follower, lidar_aeb, lidar_tracking
    ├── perception.py    # LiDAR detection, sensing degradation, target association
    ├── tracking.py      # CTRV EKF and CV KF
    ├── evaluation.py    # ground-truth logging (evaluation only)
    ├── display.py       # pygame camera / LiDAR BEV viewer
    └── config.py        # YAML loader
```

The framework is modular: sensors and agents are plug-ins registered with a decorator
(`@register_sensor`, `@register_agent`), and one YAML file defines each run. New controllers can
subclass `WaypointFollowerAgent` or `LidarTrackingAgent` and override only the control step.

## Implementation Notes

- The ego's own pose comes from CARLA ground truth and the HD map. This isolates target-tracking
  error from ego-localization error.
- If you change `fixed_delta_seconds`, set the LiDAR `rotation_frequency` to
  `1 / fixed_delta_seconds` so that each tick contains one full sweep.
- `render: false` speeds up simulation, but cameras then return black images.

## Citation

```bibtex
@misc{istvan2026cruise,
  title  = {CRUISE: Uncertainty-Aware Active Perception for LiDAR Vehicle Tracking in CARLA},
  author = {Istvan, Thomas},
  year   = {2026},
  url    = {https://github.com/thomasj2026/CRUISE}
}
```

## Acknowledgments

Built on the [CARLA](https://carla.org) open-source simulator.
