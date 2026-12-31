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
