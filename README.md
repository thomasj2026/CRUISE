# CRUISE: Uncertainty-Aware Active Perception for LiDAR Vehicle Tracking

Thomas Istvan · MAE 5810 Robot Perception, Cornell · CARLA 0.9.16

## Scope
A car following a lead vehicle in CARLA tracks it with a roof LiDAR. How well the lead is seen
depends on the follower's own motion: detection and noise get worse with range, and fog makes
this worse. CRUISE asks whether choosing the ego's speed to reduce tracking uncertainty tracks
the lead better than driving at a fixed cruise speed, without giving up safety.

## What was done
- **Perception** (`av/perception.py`): ground removal, bird's-eye-view clustering, L-shape box
  fit, and target association. The noise and detection probability depend on range and bearing
  and are fitted to CARLA data.
- **Tracking** (`av/tracking.py`): a CTRV extended Kalman filter (default) and a
  constant-velocity Kalman filter, with χ² outlier gating.
- **Active control** (`av/control.py`): sampling-based MPC. Every tick it tries 11 candidate
  accelerations over a 3 s horizon and predicts the expected tracking covariance for each,
  weighted by the chance of a detection. It picks the candidate with the lowest uncertainty +
  speed + effort + safe-gap cost. When the track is lost, a reacquisition mode closes the gap.
- **Safety layer** (`av/safety.py`): LiDAR and HD-map speed limits along the route, such as
  following distance, yielding and traffic lights. It is shared by both agents.
- **Conditions:** clear and fog (`av/weather.py`), affecting both the LiDAR and tire grip. There
  is also an optional ego-pose error of 0.3 m / 1°, τ = 5 s (`av/localization.py`).
- **Evaluation** (`av/evaluation.py`): ground truth is logged for scoring only and never fed
  back to the agents.

## Results
10 seeds per condition, 100 runs in total. The figures are per-seed medians, baseline → active.

| | Clear | Fog | Fog + pose error |
|---|---|---|---|
| Lead tracked (availability) | 52% → **92%** | 40% → **76%** | 43% → **88%** |
| Lead lost out of range | 38% → **6%** | 52% → **15%** | 42% → **5%** |
| Lead position within 1 m | 48% → **88%** | 38% → **74%** | 39% → **76%** |
| Time with TTC < 2 s | lower in 10/10 seeds | lower in 10/10 seeds | lower in 10/10 seeds |

There were no collisions in any run. The pose error sets a floor of about 0.4 m on tracking
error and makes the filter overconfident (higher NEES).

## Reproduce
```bash
pip install -r requirements.txt                                   # carla==0.9.16, numpy, pygame, pyyaml
./CarlaUE4.sh -quality-level=Low                                  # start CARLA (Windows: CarlaUE4.exe)

# one run of each agent
python run.py --config configs/active_compare.yaml --set agent.type=lidar_tracking   # baseline
python run.py --config configs/active_compare.yaml --set agent.type=lidar_active     # active
#   options: --set weather=fog  --set seed=3 --set agent.params.seed=3  --no-display

# full experiment (10 seeds x clear, fog) and summary
scripts/run_experiment.sh
EXTRA="--set agent.params.pose_noise.position_std=0.3 --set agent.params.pose_noise.heading_std_deg=1.0" \
  OUT=runs/experiment_pose scripts/run_experiment.sh                # with pose error
python scripts/compare_runs.py $(for d in runs/experiment/fog/lidar_tracking/*/; do echo baseline=$d; done) \
                               $(for d in runs/experiment/fog/lidar_active/*/;   do echo active=$d; done)

pytest -q tests                                                   # 95 offline tests, no CARLA needed
```
