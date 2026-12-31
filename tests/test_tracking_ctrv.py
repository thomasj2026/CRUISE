import math

import numpy as np
import pytest

from av.tracking import CTRVTracker, KalmanTracker, make_tracker, wrap_angle

DT = 0.05


def numerical_jacobian(f, x, eps=1e-6):
    J = np.zeros((len(x), len(x)))
    for i in range(len(x)):
        d = np.zeros(len(x)); d[i] = eps
        a, b = f(x + d), f(x - d)
        diff = a - b
        diff[3] = wrap_angle(diff[3])
        J[:, i] = diff / (2 * eps)
    return J


@pytest.mark.parametrize("state", [
    [10.0, -3.0, 8.0, 0.4, 0.3],        # turning left
    [0.0, 0.0, 12.0, -2.5, -0.6],       # sharp right turn
    [5.0, 5.0, 9.0, 1.0, 0.0],          # straight (omega -> 0 branch)
    [5.0, 5.0, 9.0, 1.0, 2e-5],         # just inside the small-omega branch
    [1.0, 2.0, 0.4, 0.2, 0.3],          # below low_speed: omega decays
])
def test_jacobian_matches_numerical_derivative(state):
    kf = CTRVTracker()
    x = np.array(state, dtype=float)
    for dt in (DT, 0.5):
        J = numerical_jacobian(lambda s: kf.f(s, dt), x)
        tol = 1e-4 if abs(x[4]) > 1e-3 else 2e-3     # near omega=0 the analytic limit is 2nd order
        assert np.allclose(kf.F(x, dt), J, atol=tol), (kf.F(x, dt), J)


def test_motion_is_continuous_at_zero_turn_rate():
    kf = CTRVTracker()
    a = kf.f(np.array([0.0, 0.0, 10.0, 0.7, 0.0]), 0.5)
    b = kf.f(np.array([0.0, 0.0, 10.0, 0.7, 2 * kf.OMEGA_EPS]), 0.5)
    assert np.allclose(a[:4], b[:4], atol=1e-3)


def test_motion_follows_a_circle_exactly():
    kf = CTRVTracker(omega_tau=0)          # pure CTRV geometry: no turn-rate relaxation
    R, v = 20.0, 10.0
    x = np.array([R, 0.0, v, math.pi / 2, v / R])            # counter-clockwise around the origin
    for _ in range(int(2 * math.pi * R / v / DT)):
        x = kf.f(x, DT)
        assert abs(math.hypot(x[0], x[1]) - R) < 1e-9
    assert np.allclose(x[:2], [R, 0.0], atol=0.3)            # about one full lap


def arc_truth(n, speed, radius, turn_start, rng=None):
    """Positions/velocities of a point driving straight, then turning (radius None: straight)."""
    th, p = 0.0, np.array([20.0, 0.0])
    out = []
    for k in range(n):
        if radius and k >= turn_start:
            th += speed / radius * DT
        v = speed * np.array([math.cos(th), math.sin(th)])
        if k:
            p = p + v * DT
        out.append((p.copy(), v.copy(), th))
    return out


def run_filter(kf, truth, rng, follow=18.0):
    """Measurements from the filter's own R, ego `follow` m behind along the current heading."""
    errs, nees, rej = [], [], 0
    for k, (p, v, th) in enumerate(truth):
        sensor = p - follow * np.array([math.cos(th), math.sin(th)])
        z = rng.multivariate_normal(p, kf.R_for(p, sensor))
        est = kf.step(k * DT, z, sensor_xy=sensor, velocity_prior=v if k == 0 else None)
        rej += est.rejected
        if k >= 60:
            e = est.x - np.r_[p, v]
            errs.append(e)
            nees.append(e @ np.linalg.solve(est.P + 1e-9 * np.eye(4), e))
    e = np.array(errs)
    return (float(np.sqrt(np.mean(np.sum(e[:, :2] ** 2, 1)))), float(np.sqrt(np.mean(np.sum(e[:, 2:] ** 2, 1)))),
            float(np.mean(nees)), rej)


@pytest.mark.parametrize("radius,speed,vel_ratio", [(12.0, 7.0, 0.75), (50.0, 10.0, 1.0)])
def test_ctrv_beats_cv_in_turns(radius, speed, vel_ratio):
    """Both stay consistent through the turn; CTRV tracks the turning velocity better, clearly so
    in a tight (12 m) turn."""
    ct, cv = [], []
    for seed in range(4):
        truth = arc_truth(240, speed, radius, turn_start=80)
        cv.append(run_filter(KalmanTracker(), truth, np.random.default_rng(seed)))
        ct.append(run_filter(CTRVTracker(), truth, np.random.default_rng(seed)))
    ct, cv = np.mean(ct, axis=0), np.mean(cv, axis=0)
    assert ct[0] < cv[0]                       # position
    assert ct[1] < vel_ratio * cv[1]           # velocity
    assert ct[2] < 6.0 and cv[2] < 6.0         # both consistent (ideal NEES 4)
    assert ct[3] <= cv[3] + 0.5


def test_ctrv_on_straight_road_costs_no_more_than_a_turn_tolerant_cv():
    """On a straight road CTRV must be as good as a CV filter loose enough to survive turns
    (accel_std 4); the straight-only CV (accel_std 2) is tighter but breaks down in turns."""
    truth = arc_truth(240, 10.0, None, 0)
    ct, cv4 = [], []
    for seed in range(4):
        cv4.append(run_filter(KalmanTracker(accel_std=4.0), truth, np.random.default_rng(seed)))
        ct.append(run_filter(CTRVTracker(), truth, np.random.default_rng(seed)))
    ct, cv4 = np.mean(ct, axis=0), np.mean(cv4, axis=0)
    assert ct[0] < 1.1 * cv4[0] and ct[1] < 1.1 * cv4[1]
    assert 1.0 < ct[2] < 6.0


def test_ctrv_consistent_on_its_own_model():
    """Truth driven by the CTRV model's own process noise: average NEES over the native 5-state ~ 5."""
    rng = np.random.default_rng(2)
    nees = []
    for _ in range(30):
        kf = CTRVTracker(accel_std=1.0, yaw_accel_std=0.3, gate_prob=None)
        x = np.array([20.0, 0.0, 10.0, 0.0, 0.0])
        for k in range(200):
            if k:
                x = kf.f(x, DT) + rng.multivariate_normal(np.zeros(5), kf.Q(x, DT) + 1e-12 * np.eye(5))
            sensor = x[:2] - 18 * np.array([math.cos(x[3]), math.sin(x[3])])
            z = rng.multivariate_normal(x[:2], kf.R_for(x[:2], sensor))
            est = kf.step(k * DT, z, sensor_xy=sensor, velocity_prior=(10.0, 0.0) if k == 0 else None)
            if k >= 40:
                e = est.state - x
                e[3] = wrap_angle(e[3])
                nees.append(e @ np.linalg.solve(est.state_cov, e))
    assert 4.2 < np.mean(nees) < 6.0


def test_oncoming_target_flips_to_positive_speed():
    """Prior says 'same way as the ego' (+x); the car actually drives towards us (-x)."""
    kf = CTRVTracker()
    est = None
    for k in range(60):
        est = kf.step(k * DT, np.array([40.0 - 8.0 * k * DT, 3.5]), sensor_xy=(0, 0), velocity_prior=(8.0, 0.0))
    assert est.speed > 0
    assert abs(wrap_angle(est.heading - math.pi)) < 0.1
    assert np.allclose(est.velocity, [-8.0, 0.0], atol=0.5)


def test_heading_prior_overrides_velocity_direction():
    kf = CTRVTracker()
    est = kf.step(0.0, np.array([10.0, 0.0]), sensor_xy=(0, 0), velocity_prior=(8.0, 0.0), heading_prior=math.pi / 2)
    assert est.heading == pytest.approx(math.pi / 2) and est.speed == pytest.approx(8.0)
    assert np.allclose(est.velocity, [0.0, 8.0], atol=1e-9)


def test_stopped_target_does_not_drift():
    """At standstill the course is unobservable: turn rate must decay, position must stay put."""
    rng = np.random.default_rng(4)
    kf = CTRVTracker()
    kf.step(0.0, np.array([15.0, 0.0]), sensor_xy=(0, 0), velocity_prior=(5.0, 0.0))
    kf.x[4] = 0.5                                             # pretend it believed in a turn
    for k in range(1, 200):
        z = np.array([15.0, 0.0]) + rng.normal(0, 0.05, 2)
        est = kf.step(k * DT, z, sensor_xy=(0, 0))
    assert est.speed < 0.5 and abs(est.yaw_rate) < 0.05
    assert np.linalg.norm(est.position - [15.0, 0.0]) < 0.1
    # a long occlusion while stopped: the prediction must not run away
    assert np.linalg.norm(kf.predicted_position(200 * DT + 5.0) - [15.0, 0.0]) < 1.5


def test_estimate_conversion_and_factory():
    kf = make_tracker({"model": "ctrv", "yaw_accel_std": 0.7})
    assert isinstance(kf, CTRVTracker) and kf.yaw_accel_std == 0.7
    assert isinstance(make_tracker({}), KalmanTracker)
    with pytest.raises(ValueError):
        make_tracker({"model": "imm"})
    est = kf.step(0.0, np.array([10.0, 2.0]), sensor_xy=(0, 0), velocity_prior=(6.0, 8.0))
    assert est.model == "ctrv" and est.state.shape == (5,) and est.P.shape == (4, 4)
    assert np.allclose(est.velocity, [6.0, 8.0]) and est.yaw_rate == 0.0
    assert np.allclose(est.P, est.P.T) and np.all(np.linalg.eigvalsh(est.P) > 0)


def test_full_chain_on_curved_road():
    """Ray-cast LiDAR, ego following a lead around a 40 m radius curve: CTRV tracks the rear face
    and velocity better than CV."""
    from av.perception import LidarTargetPerception, LidarVehicleDetector
    from test_perception import MOUNT, raycast_sweep
    results = {}
    for name, kf in (("cv", KalmanTracker()), ("ctrv", CTRVTracker())):
        rng = np.random.default_rng(5)
        per = LidarTargetPerception(LidarVehicleDetector(mount_height=MOUNT))
        R, v, gap = 40.0, 9.0, 22.0                       # lead centre 22 m of arc ahead of the ego
        pe, ve = [], []
        for k in range(240):
            t = k * DT
            s_ego = v * t
            s_lead = s_ego + gap
            curve = lambda s: (0.0 if s < 30 else (s - 30) / R)   # straight 30 m, then the curve
            def pose(s):
                if s < 30:
                    return np.array([s, 0.0]), 0.0
                th = (s - 30) / R
                return np.array([30 + R * math.sin(th), R * (1 - math.cos(th))]), th
            pe_xy, pe_th = pose(s_ego)
            pl_xy, pl_th = pose(s_lead)
            M = np.eye(4)
            M[:2, :2] = [[math.cos(pe_th), -math.sin(pe_th)], [math.sin(pe_th), math.cos(pe_th)]]
            M[:2, 3] = pe_xy; M[2, 3] = MOUNT
            rel = np.linalg.inv(M[:2, :2]) @ (pl_xy - pe_xy)
            sweep = raycast_sweep([(rel[0], rel[1], pl_th - pe_th, 4.6, 1.9, 1.5)], rng)
            m = per.step(sweep, M, t, predicted_world=kf.predicted_position(t))
            if m.new_target:
                kf.reset()
            est = kf.step(t, m.z, sensor_xy=M[:2, 3], velocity_prior=(v * math.cos(pe_th), v * math.sin(pe_th)))
            u = np.array([math.cos(pl_th), math.sin(pl_th)])
            rear = pl_xy - 2.3 * u
            w = v / R if s_lead >= 30 else 0.0
            v_rear = v * u + w * np.array([2.3 * u[1], -2.3 * u[0]])   # v + omega x r, r = -2.3 u
            if k >= 40 and est is not None:
                pe.append(np.linalg.norm(est.position - rear))
                ve.append(np.linalg.norm(est.velocity - v_rear))
        results[name] = (np.sqrt(np.mean(np.square(pe))), np.sqrt(np.mean(np.square(ve))))
    assert results["ctrv"][0] < 0.35 and results["ctrv"][1] < 0.6
    assert results["ctrv"][1] < results["cv"][1]


def test_turn_rate_relaxes_and_is_physically_limited():
    """Turns end: a coasting prediction must not drive in circles, and the filter must never
    believe in a turn rate a car cannot drive (|omega| <= max_lateral_accel / v)."""
    kf = CTRVTracker()
    x = np.array([0.0, 0.0, 9.0, 0.0, 1.0])
    for _ in range(int(2.0 / DT)):
        x = kf.f(x, DT)
    assert abs(x[4]) < 0.4                                   # ~exp(-1) after omega_tau = 2 s
    kf.step(0.0, np.array([10.0, 0.0]), sensor_xy=(0, 0), velocity_prior=(9.0, 0.0))
    kf.x[4] = 1.48                                           # 85 deg/s at 9 m/s: 13 m/s^2 sideways
    kf._normalize()
    assert kf.x[4] == pytest.approx(9.0 / 9.0)               # clipped to 9 m/s^2 / 9 m/s
    # a long coast after an overshooting turn-rate estimate stays near the straight-line path
    kf.x[4] = 1.0
    start = kf.x.copy()
    for k in range(1, 61):                                   # 3 s without measurements
        kf.predict(k * DT)
    turned = abs(math.degrees(wrap_angle(kf.x[3] - start[3])))
    assert turned < 120          # a constant 1 rad/s would turn 172 deg in 3 s
