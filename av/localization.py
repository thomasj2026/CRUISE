"""
Ego localization error (an experiment condition; default off).

The simulation gives the ego its exact pose. A real car estimates it, e.g. with a GNSS/IMU/
odometry filter, and that estimate is wrong by a slowly varying amount. Every LiDAR detection is
placed in the world with the ego pose,
    z_w = p_ego + Rot(psi_ego) z_s
so an ego pose error (dp, dpsi) moves the target measurement by
    dz = dp + dpsi * r * u_perp       (u_perp: unit vector across the line of sight)
i.e. a position offset plus an error across the line of sight that grows with range r.

PoseNoise models the pose error as first-order Gauss-Markov processes (stationary std sigma,
correlation time tau): independently for x, y and heading,
    e_k = a e_{k-1} + sqrt(1 - a^2) sigma w_k,   a = exp(-dt / tau),  w_k ~ N(0, 1)
which is what a fused localization filter's error looks like: bounded, but correlated over
seconds rather than white.

perturb(M, t) returns the sensor-to-world matrix the target pipeline uses (estimated pose
instead of true pose). covariance(z, sensor_xy) is the resulting measurement covariance,
    R_pose = sigma_p^2 I + r^2 sigma_psi^2 u_perp u_perp^T
which is added to the tracker's R, so the filter and the active planner (which plans with R)
know about it. The filter treats it as white noise although it is correlated in time: an
approximation, visible as a higher NEES.

Only the target pipeline (perception, tracking, active control) sees the estimated pose. Map
lookups (route, traffic lights, lane checks) and the safety layer keep the true pose, as if map
matching were good: the experiment isolates the effect on target tracking.
"""
import math

import numpy as np


class PoseNoise:
    def __init__(self, position_std=0.3, heading_std_deg=1.0, tau=5.0, seed=None, enabled=True):
        self.enabled = bool(enabled)
        self.position_std = float(position_std)
        self.heading_std = math.radians(float(heading_std_deg))
        self.tau = float(tau)
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.err = None                # [dx, dy, dpsi]
        self._t = None

    def step(self, t):
        """Advance the error to time t; returns [dx, dy, dpsi]."""
        sig = np.array([self.position_std, self.position_std, self.heading_std])
        if self.err is None:
            self.err = self.rng.normal(0.0, 1.0, 3) * sig        # start in steady state
        else:
            dt = max(0.0, t - self._t)
            a = math.exp(-dt / max(self.tau, 1e-6))
            self.err = a * self.err + math.sqrt(1.0 - a * a) * sig * self.rng.normal(0.0, 1.0, 3)
        self._t = t
        return self.err

    def perturb(self, M, t):
        """Sensor-to-world 4x4 matrix with the estimated (erroneous) ego pose."""
        if not self.enabled:
            return M
        dx, dy, dpsi = self.step(t)
        # rotate about the sensor's position by dpsi, then shift by (dx, dy)
        c, s = math.cos(dpsi), math.sin(dpsi)
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        out = np.array(M, dtype=float).copy()
        out[:3, :3] = Rz @ out[:3, :3]
        out[0, 3] += dx
        out[1, 3] += dy
        return out

    def covariance(self, z, sensor_xy):
        """2x2 world-frame covariance of the measurement error caused by the pose error."""
        if not self.enabled:
            return np.zeros((2, 2))
        los = np.asarray(z, dtype=float)[:2] - np.asarray(sensor_xy, dtype=float)[:2]
        r = float(np.hypot(*los))
        cov = self.position_std ** 2 * np.eye(2)
        if r > 1e-6:
            u = np.array([-los[1], los[0]]) / r
            cov = cov + (r * self.heading_std) ** 2 * np.outer(u, u)
        return cov
