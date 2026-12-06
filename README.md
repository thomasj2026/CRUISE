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
- **Degrade (controlled variable):** limited field of view or range; detection probability that
  falls with range; independent dropout; bursty outages (a two-state Gilbert-Elliott channel);
  and position noise along and across the line of sight, so the noise grows with range. The
  presets `level: none | low | medium | high` set these together.
- **Field-of-view model:** the probability of detecting a vehicle at range r and bearing θ is
  `p_d(r, θ) = 0` outside `fov_deg` or beyond `max_range`. Inside, it is
  `(1 − dropout) · Π_i 1/(1 + e^((r − r50_i)/w_i))`: the LiDAR's own falloff (fitted from logs),
  times any falloffs from the noise level and the weather. The simulation draws its misses from
  this model, and the active controller plans with it.
- **Environmental conditions (`av/weather.py`):** `weather: clear | rain | heavy_rain | fog`
  affects both the sensor and the robot. CARLA's weather changes only how the scene looks, so
  each condition also sets:
  - the LiDAR effects: a shorter detection range, more dropouts, more noise, and outages from
    spray. These are stacked on top of the noise level and also applied to the safety layer's
    view;
  - the tyre friction of the ego, the lead and all traffic, so the vehicles really do brake and
    corner worse;
  - the braking the ego plans with (safety gaps, traffic lights, controller).

  | condition | LiDAR 50 % range | dropout | noise (radial / across) | outages | friction | planned braking |
  |---|---|---|---|---|---|---|
  | clear | ~25 m (LiDAR only) | – | – | – | 1.0 | 1.0 |
  | rain | 24 m | 8 % | 5 cm / 4 mrad | 0.05 /s, 0.5 s | 0.75 | 0.8 |
  | heavy_rain | 18 m | 15 % | 10 cm / 8 mrad | 0.15 /s, 1 s | 0.6 | 0.65 |
  | fog | 15 m | 10 % | 4 cm / 3 mrad | – | 0.9 | 0.9 |

  These values are representative, not calibrated, and any of them can be overridden in the
  config.
- **Associate:** lock on to the nearest vehicle ahead, then follow it by gated nearest neighbour
  using the tracker's predicted covariance.

### 2. State Estimation (`av/tracking.py`)
Two interchangeable filters, both reporting `[x, y, vx, vy]` with covariance `P`:
- **CTRV EKF** (default): state `[x, y, v, ψ, ω]`, predicted along arcs. The covariance is
  propagated with the model Jacobian, and the heading prior comes from the HD-map lane direction.
- **CV KF:** linear constant-velocity model `[x, y, vx, vy]`, used as a comparison.

The measurement noise `R` is split into components along and across the line of sight, and both
grow with range because the LiDAR rings spread apart and fewer points land on the target. The
default model was fitted to 6.7k CARLA measurements of an Audi A2 lead vehicle at 4–28 m
(`characterize_perception.py --fit-noise`):

| Range | Along line of sight | Across line of sight |
|---|---|---|
| 5 m | 0.02 m | 0.22 m |
| 15 m | 0.11 m | 0.38 m |
| 27 m | 0.48 m | 1.04 m |

Injected degradation noise is added to `R` as well, so the filter knows the noise it is given.
Missed detections cause prediction-only steps, so `P` grows. A χ² innovation gate rejects
outliers. CTRV also has a small isotropic position process noise, which stops the across-track
variance of a stopped target from collapsing. Its turn rate relaxes towards zero while moving
and is clipped to what a car can physically do, so a coasting prediction cannot drive in circles.

### 3. Safety Layer (`av/safety.py`)
The safety layer sets a speed limit every tick. It uses only the LiDAR, the ego's own pose and
the HD map; CARLA ground truth of other actors is never used. Both the baseline and the active
controller drive under it. It applies these checks along the ego's planned route, not a straight
box ahead, so curves and turns work:
- **Path obstacles:** LiDAR points 0.3–2.5 m above the road inside the route corridor. The road
  height comes from the route waypoints, so hills are not obstacles.
- **Following distance:** each on-road vehicle cluster, buses and trucks included, gets a
  constant-velocity Kalman track. The gap to the vehicle ahead must allow stopping with reaction
  time, taking its speed into account (responsibility-sensitive-safety style).
- **Yielding:** moving vehicles off the ego's lane are predicted along the map lanes they can
  follow, or along a straight line close to the ego. If one would occupy a point of the ego's
  path at the same time as the ego, the ego stops before that point. If the ego is already too
  close to stop, it is committed and carries on. This covers oncoming traffic when turning left
  and cross traffic at junctions.
- **Caution:** stopped or creeping buses and trucks next to the path are passed at 15 km/h,
  because they can pull out into the lane.
- **Emergency:** full braking if stopping before an obstacle needs more than 5 m/s².

Traffic lights follow the proposal's step 4: CARLA's light states and the HD map, not camera
detection. The ego and the scripted lead find the next stop line on their route and brake
smoothly to stop before it on red, and on yellow when they can still stop comfortably. Before
this, cars only reacted inside CARLA's trigger volume at the line, too late to stop, and rolled
through red lights. Crossing a stop line on red is counted for evaluation (`ego_ran_red` and
`lead_ran_red` in `safety.csv`).

Each run writes `safety.csv`. `scripts/safety_report.py` summarizes it: what limited the speed,
yields, emergency brakes, collisions, and ground-truth gap and time to collision. The ground
truth there is for evaluation only.

### 4. Uncertainty-Aware Control (`av/control.py`, agent `lidar_active`)
The proposed agent is the baseline with one change: the cruise speed is chosen each tick by an
active-perception planner instead of being fixed. Traffic lights and the safety layer still cap
the chosen speed, exactly as for the baseline.

The planner is a short receding-horizon search. It tries 11 constant accelerations
(−3 … +2 m/s²) over a 3 s horizon. For each one it:

1. moves the ego along its planned route and the target along its estimated velocity, which
   gives the range r(t);
2. propagates the expected tracking covariance with a constant-velocity Kalman surrogate:
   the tracker's own process noise, then the expected update
   `P ← P − p_d(r, θ) · P Hᵀ (H P Hᵀ + R(r))⁻¹ H P`. Here `R(r)` is the tracker's range-dependent
   measurement noise, including any injected noise. `p_d(r, θ)` is the field-of-view model
   above, evaluated at the target's predicted range and bearing from the ego's predicted
   heading. With a limited field of view, the planner foresees losing the target in a turn and
   hangs back to keep it in view;
3. scores the candidate with
   `J = mean trace(P_pos) + w_speed · mean((v − v_cruise)/v_cruise)² + w_accel · a²
   + w_gap · mean(max(v − v_safe(r), 0)²)`. The last term keeps the plan outside the safety
   layer's following distance.

The agent commands the speed the best candidate reaches after 0.5 s. With no fresh track
(no measurement in the last second), it cruises like the baseline. The planner needs no
measurement values or ground truth, only the estimate `(x̂, P)` and the ego's route. It takes
about 10 ms per tick. Its choices go to the `ctrl_*` columns of `safety.csv`.

### 5. Evaluation (`av/evaluation.py`)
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

**Degraded-sensing conditions:** `configs/tracking_town03.yaml` runs CTRV and CV at every noise
level (`none`, `low`, `medium`, `high`) as shadow pipelines on the same LiDAR sweeps. Every
condition then sees the same traffic, which separate runs do not. Override any value with `--set`:

```bash
python run.py --config configs/tracking_town03.yaml
python run.py --config configs/tracking_town03.yaml --set agent.params.perception.degradation.level=high
python scripts/characterize_perception.py runs/tracking/<timestamp>/perception_ctrv_high.csv --lead-only
python scripts/replay_tracker.py runs/tracking/<timestamp>/perception.csv --ok-only \
    --config '{"model": "ctrv"}' --config '{"model": "cv"}'     # filter configs on logged measurements
```

**Baseline vs. active control** (same seed, same scenario; the lead vehicle's gaps are set so
that it can pull away from the ego):

```bash
python run.py --config configs/tracking_town03.yaml --set "agent.params.shadow_trackers=[]"
python run.py --config configs/tracking_town03.yaml --set "agent.params.shadow_trackers=[]" \
    --set agent.type=lidar_active --set agent.params.log_dir=runs/active
python scripts/compare_runs.py baseline=runs/tracking/<stamp> active=runs/active/<stamp>
```

Add `--set weather=fog` (or `rain`, `heavy_rain`) to repeat the comparison under a weather
condition, and `--set agent.params.perception.degradation.fov_deg=120` for a forward-facing
sensor.

`compare_runs.py` pools runs that share a label, such as several seeds. It reports lead-tracking
availability, RMSE, trace(P), NEES, range, collisions, red lights run, emergency brakes, TTC,
distance, speed, and RMS acceleration and jerk.

**Visualization:** set `display.sensor: lidar` to see detections (yellow), the measurement
(green), the estimate with its 2σ circle (cyan) and the true target (red) in a bird's-eye view.
Press ESC to stop. Actors are cleaned up and server settings restored on exit.

## Repository Structure

```
CRUISE/
├── config.yaml          # world, ego, sensors, agent and experiment parameters
├── configs/             # experiment configs (tracking_town03.yaml: noise-level sweep)
├── run.py               # main loop: observe → agent → control → tick
├── requirements.txt
└── av/
    ├── env.py           # CARLA connection, sync mode, spawning, reset/step/close
    ├── weather.py       # weather conditions: visual + LiDAR + tyre friction / braking
    ├── sensors.py       # sensor registry + converters (raw CARLA data → numpy)
    ├── agents.py        # agents: idle, autopilot, waypoint_follower, lidar_aeb, safe_waypoint, lidar_tracking, lidar_active
    ├── safety.py        # safety layer: path obstacles, following distance, yielding, caution
    ├── control.py       # active perception controller (expected-covariance speed planner)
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
