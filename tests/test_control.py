import math
import time

import numpy as np
import pytest

from av.control import ActivePerceptionController, detection_probability
from av.safety import SafetyLayer
from av.tracking import make_tracker


class Est:
    def __init__(self, x, P):
        self.x, self.P = np.asarray(x, float), np.asarray(P, float)


def straight(n=60, spacing=2.0):
    return np.array([[spacing * (i + 1), 0.0] for i in range(n)])


def steady_estimate(tracker, r, v):
    """Run the tracker on noiseless measurements of a target r m ahead (both at speed v) to get
    a realistic steady-state covariance."""
    tracker.reset()
    est = None
    for k in range(60):
        t = 0.05 * k
        est = tracker.step(t, np.array([r + v * t, 0.0]), sensor_xy=np.array([v * t, 0.0]),
                           velocity_prior=np.array([v, 0.0]))
    x = est.x.copy()
    x[0] -= v * 3.0                       # shift back to the ego at the origin
    return Est(x, est.P)


def controller(**kw):
    sl = SafetyLayer()
    return ActivePerceptionController(gap_fn=lambda r, v: sl._v_for_gap(r - 2.4, v), **kw)


def test_detection_probability_falls_off_with_range():
    assert detection_probability(5.0) > 0.98
    assert detection_probability(25.0) == pytest.approx(0.5)
    assert detection_probability(40.0) < 0.03


def test_closer_target_gives_lower_predicted_uncertainty():
    """The surrogate must reproduce what the logs show: far targets are tracked worse."""
    tr = make_tracker({"model": "cv"})
    c = controller(accels=[0.0])
    traces = []
    for r in (12.0, 16.0, 24.0, 32.0):
        est = steady_estimate(tr, r, 8.0)
        p = c.plan(est, tr.R_for, tr.accel_std, (0, 0), 8.0, straight(), v_ref=8.0, v_max=10.0)
        traces.append(p.mean_trace)
    assert all(a < b for a, b in zip(traces, traces[1:]))


def test_closes_in_on_a_target_drifting_out_of_range():
    """Target 24 m ahead at the ego's speed: a little faster brings it back where it is seen."""
    tr = make_tracker({"model": "cv"})
    est = steady_estimate(tr, 24.0, 7.0)
    p = controller().plan(est, tr.R_for, tr.accel_std, (0, 0), 7.0, straight(), v_ref=7.0, v_max=9.0)
    assert p.accel > 0 and p.v_cmd > 7.0
    assert p.range_end < 24.0


def test_holds_cruise_when_the_target_is_already_well_observed():
    tr = make_tracker({"model": "cv"})
    est = steady_estimate(tr, 15.0, 8.0)
    p = controller().plan(est, tr.R_for, tr.accel_std, (0, 0), 8.0, straight(), v_ref=8.0, v_max=10.0)
    assert abs(p.accel) <= 0.5 and p.v_cmd == pytest.approx(8.0, abs=0.3)


def test_never_plans_inside_the_safe_following_distance():
    """Target 9 m ahead, slower than the ego: closing in would look good for perception, but
    the gap rule forbids it."""
    tr = make_tracker({"model": "cv"})
    est = steady_estimate(tr, 9.0, 5.0)
    est.x[2] = 3.0
    p = controller().plan(est, tr.R_for, tr.accel_std, (0, 0), 8.0, straight(), v_ref=8.0, v_max=10.0)
    assert p.accel < 0 and p.v_cmd < 8.0


def test_injected_dropout_is_taken_into_account():
    """With 60% dropout the target needs to be closer for the same uncertainty."""
    tr = make_tracker({"model": "cv"})
    est = steady_estimate(tr, 18.0, 7.0)
    args = (est, tr.R_for, tr.accel_std, (0, 0), 7.0, straight())
    clean = controller().plan(*args, v_ref=7.0, v_max=9.0)
    lossy = controller().plan(*args, v_ref=7.0, v_max=9.0, p_detect_extra=lambda r, b: 0.4)
    assert lossy.mean_trace > clean.mean_trace and lossy.accel >= clean.accel


def test_follows_a_curved_route():
    R = 30.0
    th = np.linspace(0.05, math.pi, 60)
    path = np.column_stack([R * np.sin(th), R * (1 - np.cos(th))])
    tr = make_tracker({"model": "cv"})
    tgt = np.array([R * math.sin(0.7), R * (1 - math.cos(0.7))])
    est = Est([tgt[0], tgt[1], 6.0 * math.cos(0.7), 6.0 * math.sin(0.7)], np.diag([0.1, 0.1, 0.5, 0.5]))
    p = controller().plan(est, tr.R_for, tr.accel_std, (0, 0), 6.0, path, v_ref=6.0, v_max=8.0)
    assert math.isfinite(p.cost) and 0.0 <= p.v_cmd <= 8.0


def test_fast_enough_for_20_hz():
    tr = make_tracker({"model": "ctrv"})
    est = Est([20.0, 0.0, 7.0, 0.0], np.diag([0.1, 0.1, 0.5, 0.5]))
    c = controller()
    t0 = time.perf_counter()
    for _ in range(20):
        c.plan(est, tr.R_for, tr.accel_std, (0, 0), 7.0, straight(), v_ref=7.0, v_max=9.0)
    assert (time.perf_counter() - t0) / 20 < 0.03


def test_limited_fov_keeps_the_target_in_view_through_a_turn():
    """Ego about to turn right (route bends 90 deg 10 m ahead); the target continues straight on
    a parallel road segment ahead-left. With a 360 deg sensor the turn is irrelevant; with a
    90 deg forward FOV the target leaves the view once the ego turns, so the plan predicts
    higher uncertainty and prefers to slow down (stay pointed at the target longer)."""
    from av.perception import SensorDegradation
    path = [[2.0 * i, 0.0] for i in range(1, 6)] + [[10.0, -2.0 * i] for i in range(1, 40)]
    path = np.array(path)
    tr = make_tracker({"model": "cv"})
    est = Est([22.0, 0.0, 6.0, 0.0], np.diag([0.05, 0.05, 0.3, 0.3]))
    args = (est, tr.R_for, tr.accel_std, (0, 0), 6.0, path)
    wide = controller().plan(*args, v_ref=6.0, v_max=8.0,
                             p_detect_extra=SensorDegradation(fov_deg=360).detection_probability)
    narrow = controller().plan(*args, v_ref=6.0, v_max=8.0,
                               p_detect_extra=SensorDegradation(fov_deg=90).detection_probability)
    assert narrow.mean_trace > wide.mean_trace
    assert narrow.accel < wide.accel


def test_reacquisition_chases_a_lead_that_got_away_then_gives_up():
    from av.control import Reacquisition
    rq = Reacquisition(timeout=10.0, gap_ref=15.0, gain=0.5)
    assert rq.step(0.0, 5.0, 8.3) is None                 # never tracked: nothing to chase
    rq.observe(0.0, 26.0, 7.0)                            # lead last seen 26 m ahead at 7 m/s
    v = rq.step(0.05, 5.5, 8.3)
    assert v == pytest.approx(8.3)                        # far behind: speed limit
    t, v_ego = 0.05, 5.5
    for _ in range(200):                                  # ego follows the command
        t += 0.05
        v = rq.step(t, v_ego, 8.3)
        if v is None:
            break
        v_ego += float(np.clip(v - v_ego, -0.15, 0.1))
    assert rq.gap < 26.0                                  # the dead-reckoned gap closed
    assert rq.step(10.5, 8.0, 8.3) is None                # timed out: back to cruising
    rq.observe(11.0, 12.0, 7.0)                           # re-acquired
    assert rq.active(11.0) and rq.t_lost is None


def test_reacquisition_never_brakes_for_a_lead_lost_close_by():
    from av.control import Reacquisition
    rq = Reacquisition(gap_ref=15.0, gain=0.5)
    rq.observe(0.0, 9.0, 3.0)                             # lost close by (e.g. occluded)
    assert rq.step(0.05, 6.0, 8.3) is None                # cruise; the safety layer keeps the gap
