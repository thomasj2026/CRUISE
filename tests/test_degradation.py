import math

import numpy as np
import pytest

from av.perception import Detection, SensorDegradation
from av.tracking import CTRVTracker

DT = 0.05


def det(x, y):
    c = np.array([x, y], dtype=float)
    return Detection(center=c, centroid=c.copy(), extent=np.array([4.6, 1.9]), yaw=0.0, z_top=1.5, num_points=20)


def test_default_is_a_no_op():
    deg = SensorDegradation(seed=0)
    out = deg.apply([det(10.0, 2.0), det(-30.0, 5.0)], t=0.0)
    assert len(out) == 2 and all(np.array_equal(d.measured, d.center) for d in out)
    assert np.allclose(deg.covariance([10.0, 0.0], [0.0, 0.0]), 0.0)


def test_presets_and_explicit_override():
    med = SensorDegradation(level="medium")
    assert med.radial_std == 0.15 and med.dropout_prob == 0.15 and med.detect_range50 == 25.0
    over = SensorDegradation(level="medium", dropout_prob=0.0, radial_std=0.0)
    assert over.dropout_prob == 0.0 and over.radial_std == 0.0 and over.bearing_std == 0.01
    with pytest.raises(ValueError):
        SensorDegradation(level="extreme")


@pytest.mark.parametrize("x,y", [(20.0, 0.0), (6.0, 6.0)])
def test_noise_is_radial_tangential_and_matches_covariance(x, y):
    deg = SensorDegradation(radial_std=0.1, bearing_std=0.02, position_std=0.05, seed=1)
    errs = np.array([deg.apply([det(x, y)], t=k * DT)[0].measured - [x, y] for k in range(20000)])
    C = deg.covariance([x, y], [0.0, 0.0])
    assert np.allclose(np.cov(errs.T), C, atol=0.1 * np.max(C))
    r = math.hypot(x, y)
    u = np.array([x, y]) / r
    assert np.std(errs @ u) == pytest.approx(math.hypot(0.1, 0.05), rel=0.05)
    assert np.std(errs @ [-u[1], u[0]]) == pytest.approx(math.hypot(r * 0.02, 0.05), rel=0.05)
    # covariance() works in the world frame, from any sensor position
    assert np.allclose(deg.covariance([x + 100, y - 50], [100.0, -50.0]), C)


def test_detection_probability_falls_with_range():
    deg = SensorDegradation(detect_range50=20.0, detect_width=2.0, seed=2)
    assert deg.detection_probability(5.0) > 0.99 and deg.detection_probability(35.0) < 0.01
    assert deg.detection_probability(20.0) == pytest.approx(0.5)
    near = np.mean([len(deg.apply([det(10.0, 0.0)], t=k * DT)) for k in range(4000)])
    mid = np.mean([len(deg.apply([det(20.0, 0.0)], t=k * DT)) for k in range(4000)])
    assert near > 0.98 and 0.45 < mid < 0.55


def test_bursts_have_the_configured_rate_and_length():
    deg = SensorDegradation(burst_rate=0.2, burst_duration=1.5, seed=3)
    seen = np.array([len(deg.apply([det(10.0, 0.0)], t=k * DT)) for k in range(200000)])  # 10000 s
    lost = 1 - seen
    starts = np.sum((lost[1:] == 1) & (lost[:-1] == 0))
    mean_len = lost.sum() * DT / max(starts, 1)
    assert mean_len == pytest.approx(1.5, rel=0.15)
    # fraction of time in an outage: rate * duration / (1 + rate * duration)
    assert lost.mean() == pytest.approx(0.3 / 1.3, rel=0.15)
    # misses come in runs, not independently: a miss is very likely followed by another
    assert np.mean(lost[1:][lost[:-1] == 1]) > 0.9


def test_same_seed_same_degradation():
    a, b = SensorDegradation(level="high", seed=7), SensorDegradation(level="high", seed=7)
    for k in range(200):
        da, db = a.apply([det(15.0, 1.0)], t=k * DT), b.apply([det(15.0, 1.0)], t=k * DT)
        assert len(da) == len(db) and all(np.array_equal(p.measured, q.measured) for p, q in zip(da, db))


def test_filter_stays_consistent_with_injected_noise():
    """Noise-free detections + 'high' noise, and the tracker told via extra_cov: the filter's error
    must match its covariance (NEES ~4), and be clearly worse than without injected noise."""
    nees, err = {}, {}
    for level in ("none", "high"):
        deg = SensorDegradation(level=level, detect_range50=0, burst_rate=0.0, dropout_prob=0.0, seed=4)
        kf = CTRVTracker(extra_cov=deg.covariance, sigma_radial=0.01, sigma_tangential=0.01,
                         radial_growth=0.0, tangential_growth=0.0, gate_prob=None)
        n, e = [], []
        for k in range(600):
            truth = np.array([20.0 + 8.0 * k * DT, 0.0])
            sensor = truth - [15.0, 2.0]
            out = deg.apply([det(15.0, 2.0)], t=k * DT)
            z = sensor + out[0].measured
            est = kf.step(k * DT, z, sensor_xy=sensor, velocity_prior=(8.0, 0.0) if k == 0 else None)
            if k >= 40:
                d = est.x - np.r_[truth, 8.0, 0.0]
                n.append(d @ np.linalg.solve(est.P + 1e-9 * np.eye(4), d))
                e.append(np.hypot(*d[:2]))
        nees[level], err[level] = np.mean(n), np.sqrt(np.mean(np.square(e)))
    assert 2.0 < nees["high"] < 6.0
    assert err["high"] > 3 * err["none"]


def test_bearing_limited_field_of_view():
    deg = SensorDegradation(fov_deg=120.0, max_range=40.0)
    assert deg.detection_probability(10.0, 0.0) == 1.0
    assert deg.detection_probability(10.0, math.radians(55)) == 1.0
    assert deg.detection_probability(10.0, math.radians(65)) == 0.0     # outside +-60 deg
    assert deg.detection_probability(45.0, 0.0) == 0.0                  # beyond max range
    assert deg.detection_probability(10.0) == 1.0                        # bearing not checked
    out = deg.apply([det(10.0, 0.0), det(3.0, 8.0)], t=0.0)              # second at 69 deg
    assert len(out) == 1


def test_weather_stacks_on_a_noise_level():
    w = dict(dropout_prob=0.1, radial_std=0.2, detect_range50=20.0, detect_width=2.0,
             burst_rate=0.1, burst_duration=2.0)
    deg = SensorDegradation(level="medium", weather=w)
    assert deg.dropout_prob == pytest.approx(1 - 0.85 * 0.9)
    assert deg.radial_std == pytest.approx(math.hypot(0.15, 0.2))
    assert deg.burst_rate == pytest.approx(0.2) and deg.burst_duration == pytest.approx(1.5)
    # both range falloffs apply: 0.5 at 20 m from the weather times ~0.92 from the level
    p = deg.detection_probability(20.0) / (1 - deg.dropout_prob)
    assert p == pytest.approx(0.5 / (1 + math.exp(-5.0 / 2.0)))
    # weather alone on a clean sensor
    only = SensorDegradation(weather={"detect_range50": 15.0})
    assert only.detection_probability(15.0) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        SensorDegradation(weather={"visibility": 3})
