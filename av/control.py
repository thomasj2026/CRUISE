"""
Uncertainty-aware active perception controller (methodology step 3).

Chooses the ego's speed so that the target vehicle stays where the LiDAR measures it well, while
staying near the cruise speed and comfortable. The safety layer (av/safety.py) still has the
last word: the commanded speed is capped by its limit downstream.

Each tick, a short receding-horizon search:
  1. Candidates: constant accelerations a in `accels` held for `horizon` s (speed clipped to
     [0, v_max]).
  2. For each candidate, predict the ego along its route (position and heading) and the target
     with its estimated velocity, so the range r(t) and the bearing b(t) of the target in the
     sensor frame over the horizon.
  3. Propagate the expected tracking covariance with a constant-velocity Kalman surrogate:
     prediction with the tracker's process noise, then the expected update for `meas_per_step`
     measurements of noise R(r) (the tracker's own range-dependent model, incl. injected noise),
     each arriving with probability p_d(r, b) (the FOV model: the LiDAR's range falloff times
     the sensing limits, i.e. a limited field of view, maximum range, dropout and weather):
         P <- P - p_d * P H' (H P H' + R)^-1 H P
     With a limited FOV the target drops out of view in a turn, so candidates that keep it in
     view (e.g. hanging back on a curve) score better.
     This is the expected-information (modified Riccati) approximation: it needs no measurement
     values, only where the ego will be.
  4. Cost  J(a) = mean_t trace(P_pos(t))
                  + w_speed * mean_t ((v(t) - v_ref) / v_ref)^2
                  + w_accel * a^2
                  + w_gap * mean_t max(v(t) - v_safe(r(t)), 0)^2
     v_safe is the safety layer's following-distance speed for the predicted gap. The first term is the perception objective; the others keep progress and comfort.
  5. Command the speed the best candidate reaches after `command_lead` s.

Nothing here uses ground truth: the inputs are the tracker's estimate (x, P), its measurement
model, the ego's own state and route, and a calibrated detection model p_d(r).
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .safety import path_arclength


def detection_probability(r, r50=25.0, width=4.0, p_max=1.0):
    """Probability that the target is measured at range r (m). Logistic fit to the lead-vehicle
    logs (Town03, 32-channel LiDAR): ~0.96 at 10-14 m, ~0.8 at 18-20 m, 50% at 25 m."""
    return p_max / (1.0 + math.exp((r - r50) / max(width, 1e-6)))


@dataclass
class ControlPlan:
    v_cmd: float                 # commanded speed, m/s
    accel: float                 # chosen candidate acceleration, m/s^2
    cost: float
    mean_trace: float            # predicted mean trace(P_pos) over the horizon, m^2
    range_end: float             # predicted range to the target at the end of the horizon, m
    costs: dict = field(default_factory=dict)


class ActivePerceptionController:
    def __init__(self, horizon=3.0, dt=0.1, meas_per_step=2, accels=None, w_speed=0.5, w_accel=0.02,
                 command_lead=0.5, detect_r50=25.0, detect_width=4.0, detect_pmax=1.0, w_gap=10.0, gap_fn=None):
        self.horizon, self.dt, self.meas_per_step = float(horizon), float(dt), int(meas_per_step)
        self.accels = np.asarray(accels if accels is not None else np.linspace(-3.0, 2.0, 11), dtype=float)
        self.w_speed, self.w_accel, self.w_gap = float(w_speed), float(w_accel), float(w_gap)
        self.command_lead = float(command_lead)
        self.detect = dict(r50=float(detect_r50), width=float(detect_width), p_max=float(detect_pmax))
        self.gap_fn = gap_fn          # optional f(range, v_target) -> max safe ego speed

    def p_detect(self, r):
        return detection_probability(r, **self.detect)

    def plan(self, est, R_for, accel_std, ego_xy, ego_speed, path_xy, v_ref, v_max,
             p_detect_extra=None):
        """
        est          TrackEstimate of the target (x = [px, py, vx, vy], P 4x4)
        R_for        f(z_world, sensor_xy) -> 2x2 measurement covariance (the tracker's model)
        accel_std    the tracker's process noise (m/s^2, continuous white-noise acceleration)
        ego_xy       ego (sensor) position now; path_xy: its route ahead, (N, 2)
        v_ref        cruise speed the ego would otherwise drive; v_max: speed cap
        p_detect_extra  optional f(r, bearing) multiplying p_d: the simulated sensing limits
                        (SensorDegradation.detection_probability: FOV, max range, dropout, weather);
                        bearing in rad in the sensor frame, 0 = straight ahead
        """
        dt, n = self.dt, max(1, int(round(self.horizon / self.dt)))
        path = np.vstack([np.asarray(ego_xy, dtype=float)[:2], np.asarray(path_xy, dtype=float)[:, :2]])
        s_path = path_arclength(path)
        seg = np.diff(path, axis=0)
        seg_heading = np.arctan2(seg[:, 1], seg[:, 0]) if len(seg) else np.zeros(1)
        x0, P0 = np.asarray(est.x, dtype=float), np.asarray(est.P, dtype=float)
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = accel_std ** 2
        a3, a2, a1 = dt ** 3 / 3, dt ** 2 / 2, dt
        Q = q * np.array([[a3, 0, a2, 0], [0, a3, 0, a2], [a2, 0, a1, 0], [0, a2, 0, a1]])
        H = np.zeros((2, 4))
        H[0, 0] = H[1, 1] = 1.0
        times = dt * np.arange(1, n + 1)
        target = x0[:2][None] + times[:, None] * x0[2:][None]          # CV prediction of the target
        v_tgt = float(np.hypot(*x0[2:]))

        best, costs = None, {}
        for a in self.accels:
            # ego speed / position profile
            v = np.clip(ego_speed + a * times, 0.0, v_max)
            s = np.cumsum(v * dt)
            ego = np.column_stack([np.interp(s, s_path, path[:, 0]), np.interp(s, s_path, path[:, 1])])
            # beyond the planned route: keep going straight
            over = s > s_path[-1]
            if np.any(over) and len(path) >= 2:
                u = path[-1] - path[-2]
                u = u / max(np.linalg.norm(u), 1e-9)
                ego[over] = path[-1] + (s[over] - s_path[-1])[:, None] * u
            los = target - ego
            rng = np.linalg.norm(los, axis=1)
            idx = np.clip(np.searchsorted(s_path, s, side="right") - 1, 0, len(seg_heading) - 1)
            bearing = np.arctan2(los[:, 1], los[:, 0]) - seg_heading[idx]
            bearing = (bearing + np.pi) % (2 * np.pi) - np.pi
            # safety: a steep penalty on planned speeds the following distance does not allow
            # (soft, so that when every candidate is too fast the least bad one, i.e. the
            # hardest braking, wins; the safety layer enforces the hard limit downstream)
            excess = 0.0
            if self.gap_fn is not None:
                allowed = np.array([self.gap_fn(g, v_tgt) for g in rng])
                excess = float(np.mean(np.maximum(v - allowed, 0.0) ** 2))
            P = P0.copy()
            tr = np.empty(n)
            for k in range(n):
                P = F @ P @ F.T + Q
                pd = self.p_detect(rng[k]) * (p_detect_extra(rng[k], bearing[k]) if p_detect_extra else 1.0)
                if pd > 1e-3:
                    R = np.asarray(R_for(target[k], ego[k]), dtype=float) / self.meas_per_step
                    S = H @ P @ H.T + R
                    K = P @ H.T @ np.linalg.inv(S)
                    P = P - pd * (K @ H @ P)
                    P = 0.5 * (P + P.T)
                tr[k] = P[0, 0] + P[1, 1]
            mean_trace = float(tr.mean())
            vref = max(v_ref, 0.5)
            cost = mean_trace + self.w_gap * excess + self.w_speed * float(np.mean(((v - v_ref) / vref) ** 2)) + self.w_accel * a * a
            costs[float(a)] = cost
            if best is None or cost < best[0]:
                best = (cost, a, v, mean_trace, rng[-1])
        cost, a, v, mean_trace, r_end = best
        k = min(len(v) - 1, max(0, int(round(self.command_lead / dt)) - 1))
        return ControlPlan(v_cmd=float(v[k]), accel=float(a), cost=float(cost), mean_trace=mean_trace,
                           range_end=float(r_end), costs=costs)
