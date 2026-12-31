import math

import numpy as np
import pytest

from av.perception import LidarTargetPerception, LidarVehicleDetector
from av.tracking import KalmanTracker

DT = 0.05
# Simple range/bearing noise (no range growth): these tests check the filter math and gating.
SIMPLE_R = dict(sigma_radial=0.15, sigma_bearing=0.025, sigma_tangential=0.0,
                radial_growth=0.0, tangential_growth=0.0)


def simulate_cv(rng, tracker, n=400, accel_std=2.0, v0=(8.0, 1.0), sensor=lambda k: (0.0, 0.0),
                start=(15.0, 3.0), miss=lambda k: False):
    """Truth follows the filter's own model; measurements are drawn from the filter's own R."""
    x = np.array([*start, *v0], dtype=float)
    Q = KalmanTracker(accel_std=accel_std).Q(DT)          # truth process noise, continuous model
    out = []
    for k in range(n):
        if k:
            x = tracker.F(DT) @ x + rng.multivariate_normal(np.zeros(4), Q)
        s = np.array(sensor(k))
        z = None
        if not miss(k):
            z = rng.multivariate_normal(x[:2], tracker.R_for(x[:2], s))
        est = tracker.step(k * DT, z, sensor_xy=s)
        out.append((x.copy(), z, est))
    return out


def test_consistent_on_matched_model():
    """When reality follows the model, the average NEES must be ~4 (chi-square, 4 dof)."""
    rng = np.random.default_rng(0)
    nees, nis = [], []
    for run in range(30):
        kf = KalmanTracker(accel_std=2.0, gate_prob=None, **SIMPLE_R)
        for x, z, est in simulate_cv(rng, kf, n=200, sensor=lambda k: (0.4 * k, 0.0))[20:]:
            e = est.x - x
            nees.append(e @ np.linalg.solve(est.P, e))
            if est.nis is not None:
                nis.append(est.nis)
    assert 3.6 < np.mean(nees) < 4.4
    assert 1.8 < np.mean(nis) < 2.2


def test_filter_beats_raw_measurements():
    rng = np.random.default_rng(1)
    kf = KalmanTracker(accel_std=0.5, sigma_radial=0.3, sigma_bearing=0.03, sigma_tangential=0.0,
                       radial_growth=0.0, tangential_growth=0.0, gate_prob=None)
    res = simulate_cv(rng, kf, n=400, accel_std=0.5)[40:]
    meas = np.sqrt(np.mean([np.sum((z - x[:2]) ** 2) for x, z, _ in res]))
    filt = np.sqrt(np.mean([np.sum((est.x[:2] - x[:2]) ** 2) for x, _, est in res]))
    vel = np.sqrt(np.mean([np.sum((est.x[2:] - x[2:]) ** 2) for x, _, est in res]))
    zs = np.array([z for _, z, _ in res])
    naive = np.sqrt(np.mean(np.sum((np.diff(zs, axis=0) / DT - np.array([x[2:] for x, _, _ in res[1:]])) ** 2, 1)))
    assert filt < 0.6 * meas
    assert vel < 1.0 and vel < 0.1 * naive     # vs differentiating raw measurements


def test_covariance_grows_while_coasting_and_shrinks_on_update():
    rng = np.random.default_rng(2)
    kf = KalmanTracker()
    res = simulate_cv(rng, kf, n=100, miss=lambda k: 50 <= k < 70)
    tr = [est.trace_position for _, _, est in res]
    coast = tr[49:70]
    assert all(b > a for a, b in zip(coast, coast[1:]))           # monotone growth while missed
    assert tr[70] < 0.5 * tr[69]                                   # one update pulls it back down
    assert res[69][2].time_since_update == pytest.approx(20 * DT)
    assert not res[60][2].updated and res[70][2].updated


def test_measurement_covariance_follows_line_of_sight():
    kf = KalmanTracker(sigma_radial=0.05, sigma_bearing=0.01, sigma_tangential=0.0,
                       radial_growth=0.0, tangential_growth=0.0)
    R_ahead = kf.R_for([20.0, 0.0], [0.0, 0.0])                    # line of sight along +x
    assert R_ahead[0, 0] == pytest.approx(0.05 ** 2)
    assert R_ahead[1, 1] == pytest.approx((20 * 0.01) ** 2)
    R_side = kf.R_for([0.0, 20.0], [0.0, 0.0])                      # along +y: axes swap
    assert R_side[0, 0] == pytest.approx((20 * 0.01) ** 2) and R_side[1, 1] == pytest.approx(0.05 ** 2)
    R_diag = kf.R_for([10.0, 10.0], [0.0, 0.0])
    assert np.allclose(R_diag, R_diag.T) and np.all(np.linalg.eigvalsh(R_diag) > 0)
    kf2 = KalmanTracker(R=[[0.1, 0], [0, 0.2]], extra_position_std=0.3)
    assert np.allclose(kf2.R_for([5, 5], [0, 0]), [[0.19, 0], [0, 0.29]])


def test_gate_rejects_outlier_then_recovers_from_divergence():
    kf = KalmanTracker(max_rejections=3, **SIMPLE_R)
    kf.step(0.0, np.array([20.0, 0.0]), sensor_xy=(0, 0), velocity_prior=(10.0, 0.0))
    for k in range(1, 20):
        kf.step(k * DT, np.array([20.0 + 10.0 * k * DT, 0.0]), sensor_xy=(0, 0))
    est = kf.step(20 * DT, np.array([40.0, 5.0]), sensor_xy=(0, 0))   # 5 m sideways jump
    assert est.rejected and not est.updated and est.nis > 13.8
    assert abs(est.x[1]) < 0.1                                         # ignored
    # the target really did jump (e.g. a different car): after 3 rejections the track restarts
    for k in (21, 22):
        est = kf.step(k * DT, np.array([20.0 + 10.0 * k * DT, 5.0]), sensor_xy=(0, 0))
    assert est.initialized and est.updated and abs(est.x[1] - 5.0) < 1e-9


def test_no_track_until_first_measurement_and_velocity_prior():
    kf = KalmanTracker()
    assert kf.step(0.0, None) is None and kf.predicted_position(0.0) is None
    est = kf.step(0.05, np.array([10.0, 2.0]), sensor_xy=(0, 0), velocity_prior=(7.0, 0.0))
    assert est.initialized and np.allclose(est.x, [10.0, 2.0, 7.0, 0.0])
    assert np.allclose(kf.predicted_position(1.05), [17.0, 2.0])
    assert kf.step(0.05, None).x is not None                           # dt = 0: no-op predict


def test_perception_and_filter_on_raycast_lead_vehicle():
    """Full chain on ray-cast sweeps: lead brakes from 12 to 6 m/s while the ego holds 10 m/s.
    The filter must track the rear face and its velocity, through a 1 s occlusion."""
    from test_perception import MOUNT, raycast_sweep
    rng = np.random.default_rng(3)
    per = LidarTargetPerception(LidarVehicleDetector(mount_height=MOUNT))
    kf = KalmanTracker(accel_std=2.0)
    lead_x, lead_v = 20.0, 12.0
    pos_err, vel_err = [], []
    for k in range(200):
        t = k * DT
        ego_x = 10.0 * t
        if 60 <= k < 100:
            lead_v = max(6.0, lead_v - 3.0 * DT)        # brake at 3 m/s^2
        lead_x += lead_v * DT
        M = np.eye(4); M[0, 3] = ego_x; M[2, 3] = MOUNT
        occluded = 120 <= k < 140
        cars = [] if occluded else [(lead_x - ego_x, 0.0, 0.0, 4.6, 1.9, 1.5)]
        m = per.step(raycast_sweep(cars, rng), M, t, predicted_world=kf.predicted_position(t))
        if m.new_target:
            kf.reset()
        est = kf.step(t, m.z, sensor_xy=M[:2, 3], velocity_prior=(10.0, 0.0))
        if occluded:
            assert not est.updated
        if k >= 20:
            pos_err.append(np.linalg.norm(est.x[:2] - [lead_x - 2.3, 0.0]))
            vel_err.append(np.linalg.norm(est.x[2:] - [lead_v, 0.0]))
    pos_err, vel_err = np.array(pos_err), np.array(vel_err)
    assert np.sqrt(np.mean(pos_err ** 2)) < 0.3
    assert np.sqrt(np.mean(vel_err ** 2)) < 0.8
    assert pos_err.max() < 1.0                         # including the end of the occlusion
