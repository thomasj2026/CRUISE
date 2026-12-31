import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

CHI2_2DOF = {0.95: 5.991, 0.99: 9.210, 0.999: 13.816}


def wrap_angle(a):
    return math.atan2(math.sin(a), math.cos(a))


@dataclass
class TrackEstimate:
    t: float
    x: np.ndarray                    # (4,) [px, py, vx, vy], world frame
    P: np.ndarray                    # (4, 4) covariance of x
    updated: bool                    # a measurement was used this tick
    rejected: bool = False           # a measurement arrived but failed the gate
    nis: Optional[float] = None      # NIS of the measurement (2 dof)
    time_since_update: float = 0.0   # s
    initialized: bool = False        # the track was (re)started this tick
    model: str = "cv"
    state: Optional[np.ndarray] = None       # Native state (CTRV: [px, py, v, psi, omega])
    state_cov: Optional[np.ndarray] = None   # its covariance

    @property
    def position(self):
        return self.x[:2]

    @property
    def velocity(self):
        return self.x[2:]

    @property
    def position_cov(self):
        return self.P[:2, :2]

    @property
    def velocity_cov(self):
        return self.P[2:, 2:]

    @property
    def trace_position(self):
        return float(np.trace(self.P[:2, :2]))

    @property
    def trace_velocity(self):
        return float(np.trace(self.P[2:, 2:]))

    @property
    def speed(self):
        return float(self.state[2]) if self.model == "ctrv" else float(np.hypot(*self.x[2:]))

    @property
    def heading(self):
        return float(self.state[3]) if self.model == "ctrv" else float(math.atan2(self.x[3], self.x[2]))

    @property
    def yaw_rate(self):
        return float(self.state[4]) if self.model == "ctrv" else None


class _TrackerBase:
    n = 4
    model = "base"

    # Noise defaults fitted to CARLA data (characterize_perception.py --fit-noise)
    def __init__(self, sigma_radial=0.02, sigma_bearing=0.0, extra_position_std=0.0, R=None,
                 gate_prob=0.999, max_rejections=5, min_range=1.0, sigma_tangential=0.22,
                 radial_growth=0.04, radial_power=2.5, tangential_growth=0.14, tangential_power=2.0,
                 extra_cov=None):
        self.sigma_radial = float(sigma_radial)
        self.sigma_bearing = float(sigma_bearing)
        self.sigma_tangential = float(sigma_tangential)
        self.radial_growth, self.radial_power = float(radial_growth), float(radial_power)
        self.tangential_growth, self.tangential_power = float(tangential_growth), float(tangential_power)
        self.extra_position_std = float(extra_position_std)
        self.extra_cov = extra_cov       # Optional (z, sensor_xy) -> 2x2 extra noise
        self.R_fixed = None if R is None else np.asarray(R, dtype=float).reshape(2, 2)
        self.gate = None if gate_prob is None else CHI2_2DOF[gate_prob]
        self.max_rejections = int(max_rejections)
        self.min_range = float(min_range)
        self.H = np.zeros((2, self.n))
        self.H[0, 0] = self.H[1, 1] = 1.0
        self.reset()

    def reset(self):
        self.x = None
        self.P = None
        self.t = None
        self.t_update = None
        self.rejections = 0

    @property
    def initialized(self):
        return self.x is not None

    def measurement_std(self, rng):
        q = rng / 10.0
        sr = math.sqrt(self.sigma_radial ** 2 + (self.radial_growth * q ** self.radial_power) ** 2)
        st = math.sqrt(self.sigma_tangential ** 2 + (rng * self.sigma_bearing) ** 2
                       + (self.tangential_growth * q ** self.tangential_power) ** 2)
        return sr, st

    def R_for(self, z, sensor_xy):
        extra = self.extra_position_std ** 2 * np.eye(2)
        if self.extra_cov is not None:
            extra = extra + np.asarray(self.extra_cov(z, sensor_xy), dtype=float)
        if self.R_fixed is not None:
            return self.R_fixed + extra
        los = np.asarray(z, dtype=float) - np.asarray(sensor_xy, dtype=float)
        rng = max(float(np.hypot(*los)), self.min_range)
        ur = los / rng
        rot = np.array([[ur[0], -ur[1]], [ur[1], ur[0]]])          # columns: radial, tangential
        sr, st = self.measurement_std(rng)
        return rot @ np.diag([sr ** 2, st ** 2]) @ rot.T + extra

    def initialize(self, z, t, sensor_xy, velocity=None, heading=None):
        self.x, self.P = self._init_state(np.asarray(z, dtype=float), self.R_for(z, sensor_xy),
                                          velocity, heading)
        self.t = self.t_update = float(t)
        self.rejections = 0

    def predicted(self, t):
        return self._predict_state(self.x, self.P, max(0.0, float(t) - self.t))

    def predict(self, t):
        if t > self.t:
            self.x, self.P = self.predicted(t)
            self.t = float(t)
            self._normalize()

    def update(self, z, sensor_xy):
        z = np.asarray(z, dtype=float)
        R = self.R_for(z, sensor_xy)
        H = self.H
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        nis = float(y @ np.linalg.solve(S, y))
        if self.gate is not None and nis > self.gate:
            return False, nis
        K = self.P @ H.T @ np.linalg.inv(S)
        I_KH = np.eye(self.n) - K @ H
        self.x = self.x + K @ y
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T      # Joseph form: stays symmetric PSD
        self._normalize()
        self.t_update = self.t
        return True, nis

    def step(self, t, z=None, sensor_xy=None, velocity_prior=None, heading_prior=None):
        if not self.initialized:
            if z is None:
                return None
            self.initialize(z, t, sensor_xy, velocity_prior, heading_prior)
            return self._estimate(t, updated=True, initialized=True)
        self.predict(t)
        if z is None:
            return self._estimate(t, updated=False)
        accepted, nis = self.update(z, sensor_xy)
        if accepted:
            self.rejections = 0
            return self._estimate(t, updated=True, nis=nis)
        self.rejections += 1
        if self.rejections >= self.max_rejections:
            v4, _ = self._as_cv()
            self.reset()
            self.initialize(z, t, sensor_xy, v4[2:])
            return self._estimate(t, updated=True, nis=nis, initialized=True)
        return self._estimate(t, updated=False, rejected=True, nis=nis)

    def predicted_position(self, t):
        if not self.initialized:
            return None
        return self.predicted(t)[0][:2]

    def predicted_position_cov(self, t):
        if not self.initialized:
            return None, None
        x, P = self.predicted(t)
        return x[:2].copy(), P[:2, :2].copy()

    def _normalize(self):
        pass

    def _as_cv(self):
        return self.x.copy(), self.P.copy()

    def _estimate(self, t, updated, rejected=False, nis=None, initialized=False):
        x4, P4 = self._as_cv()
        return TrackEstimate(t=float(t), x=x4, P=P4, updated=updated, rejected=rejected, nis=nis,
                             time_since_update=float(t) - self.t_update, initialized=initialized,
                             model=self.model, state=self.x.copy(), state_cov=self.P.copy())


# Constant velocity (linear KF)
class KalmanTracker(_TrackerBase):
    n = 4
    model = "cv"

    def __init__(self, accel_std=2.0, init_velocity_std=5.0, **kwargs):
        self.accel_std = float(accel_std)
        self.init_velocity_std = float(init_velocity_std)
        super().__init__(**kwargs)

    @staticmethod
    def F(dt):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        return F

    def Q(self, dt):
        q = self.accel_std ** 2
        a, b, c = dt ** 3 / 3.0, dt ** 2 / 2.0, dt
        return q * np.array([[a, 0, b, 0],
                             [0, a, 0, b],
                             [b, 0, c, 0],
                             [0, b, 0, c]])

    def _init_state(self, z, R, velocity, heading):
        x = np.array([z[0], z[1], 0.0, 0.0])
        if velocity is not None:
            x[2:] = np.asarray(velocity, dtype=float)[:2]
        P = np.zeros((4, 4))
        P[:2, :2] = R
        P[2:, 2:] = self.init_velocity_std ** 2 * np.eye(2)
        return x, P

    def _predict_state(self, x, P, dt):
        F = self.F(dt)
        return F @ x, F @ P @ F.T + self.Q(dt)


# Constant turn rate and velocity (EKF)
class CTRVTracker(_TrackerBase):
    n = 5
    model = "ctrv"
    OMEGA_EPS = 1e-4

    def __init__(self, accel_std=2.0, yaw_accel_std=0.3, init_speed_std=5.0, init_heading_std=0.5,
                 init_yaw_rate_std=0.3, low_speed=1.0, omega_decay=0.5, position_noise_std=0.13,
                 omega_tau=2.0, max_lateral_accel=9.0, max_yaw_rate=1.5, **kwargs):
        self.accel_std = float(accel_std)
        self.yaw_accel_std = float(yaw_accel_std)
        self.init_speed_std = float(init_speed_std)
        self.init_heading_std = float(init_heading_std)
        self.init_yaw_rate_std = float(init_yaw_rate_std)
        self.low_speed = float(low_speed)
        self.omega_decay = float(omega_decay)
        self.position_noise_std = float(position_noise_std)
        self.omega_tau = None if not omega_tau else float(omega_tau)
        self.max_lateral_accel = None if not max_lateral_accel else float(max_lateral_accel)
        self.max_yaw_rate = None if not max_yaw_rate else float(max_yaw_rate)
        super().__init__(**kwargs)

    # Model
    def f(self, x, dt):
        px, py, v, psi, w = x
        if abs(w) > self.OMEGA_EPS:
            psi1 = psi + w * dt
            px += v / w * (math.sin(psi1) - math.sin(psi))
            py += v / w * (math.cos(psi) - math.cos(psi1))
        else:                                     # 2nd-order expansion: smooth across the switch
            px += v * dt * (math.cos(psi) - math.sin(psi) * w * dt / 2.0)
            py += v * dt * (math.sin(psi) + math.cos(psi) * w * dt / 2.0)
        psi = wrap_angle(psi + w * dt)
        w *= self._omega_factor(v, dt)
        return np.array([px, py, v, psi, w])

    def _omega_factor(self, v, dt):
        if abs(v) < self.low_speed:
            return math.exp(-dt / self.omega_decay)
        return math.exp(-dt / self.omega_tau) if self.omega_tau else 1.0

    def omega_limit(self, v):
        lim = []
        if self.max_lateral_accel:
            lim.append(self.max_lateral_accel / max(abs(v), self.low_speed))
        if self.max_yaw_rate:
            lim.append(self.max_yaw_rate)
        return min(lim) if lim else None

    def F(self, x, dt):
        _, _, v, psi, w = x
        F = np.eye(5)
        s, c = math.sin(psi), math.cos(psi)
        if abs(w) > self.OMEGA_EPS:
            psi1 = psi + w * dt
            s1, c1 = math.sin(psi1), math.cos(psi1)
            F[0, 2] = (s1 - s) / w
            F[0, 3] = v / w * (c1 - c)
            F[0, 4] = v / w ** 2 * (s - s1) + v / w * dt * c1
            F[1, 2] = (c - c1) / w
            F[1, 3] = v / w * (s1 - s)
            F[1, 4] = v / w ** 2 * (c1 - c) + v / w * dt * s1
        else:                                     # derivatives of the 2nd-order expansion in f
            F[0, 2] = dt * (c - s * w * dt / 2.0)
            F[0, 3] = -v * dt * (s + c * w * dt / 2.0)
            F[0, 4] = -v * s * dt ** 2 / 2.0
            F[1, 2] = dt * (s + c * w * dt / 2.0)
            F[1, 3] = v * dt * (c - s * w * dt / 2.0)
            F[1, 4] = v * c * dt ** 2 / 2.0
        F[3, 4] = dt
        F[4, 4] = self._omega_factor(v, dt)
        return F

    def Q(self, x, dt):
        psi = x[3]
        u = np.array([math.cos(psi), math.sin(psi)])
        a, b, c = dt ** 3 / 3.0, dt ** 2 / 2.0, dt
        Q = np.zeros((5, 5))
        qa, qw = self.accel_std ** 2, self.yaw_accel_std ** 2
        Q[:2, :2] = qa * a * np.outer(u, u)
        Q[:2, 2] = Q[2, :2] = qa * b * u
        Q[2, 2] = qa * c
        Q[3:, 3:] = qw * np.array([[a, b], [b, c]])
        # Small position random walk keeps cross-track variance from collapsing
        Q[:2, :2] += self.position_noise_std ** 2 * dt * np.eye(2)
        return Q

    # Filter hooks
    def _init_state(self, z, R, velocity, heading):
        v, psi = 0.0, 0.0
        heading_std = math.pi                     # nothing known
        if velocity is not None and np.hypot(*np.asarray(velocity, dtype=float)[:2]) > 0.5:
            vel = np.asarray(velocity, dtype=float)[:2]
            v, psi = float(np.hypot(*vel)), math.atan2(vel[1], vel[0])
            heading_std = self.init_heading_std
        if heading is not None:
            psi, heading_std = float(heading), self.init_heading_std
        x = np.array([z[0], z[1], v, wrap_angle(psi), 0.0])
        P = np.zeros((5, 5))
        P[:2, :2] = R
        P[2, 2] = self.init_speed_std ** 2
        P[3, 3] = heading_std ** 2
        P[4, 4] = self.init_yaw_rate_std ** 2
        return x, P

    def _predict_state(self, x, P, dt):
        if dt <= 0.0:
            return x.copy(), P.copy()
        F = self.F(x, dt)
        return self.f(x, dt), F @ P @ F.T + self.Q(x, dt)

    def _normalize(self):
        if self.x[2] < 0.0:                       # v < 0  ==  v > 0 with the course reversed
            self.x[2] = -self.x[2]
            self.x[3] += math.pi
            J = np.eye(5)
            J[2, 2] = -1.0
            self.P = J @ self.P @ J.T
        self.x[3] = wrap_angle(self.x[3])
        lim = self.omega_limit(self.x[2])       # project onto physically possible turn rates
        if lim is not None and abs(self.x[4]) > lim:
            self.x[4] = math.copysign(lim, self.x[4])

    # Fixed antithetic samples for state -> [px, py, vx, vy]
    _STD_SAMPLES = (lambda z: np.hstack([z, -z]))(np.random.default_rng(12345).standard_normal((5, 256)))

    def _as_cv(self):
        L = self._sqrt_cov(self.P)
        S = self.x[:, None] + L @ self._STD_SAMPLES                       # (5, K)
        Y = np.vstack([S[0], S[1], S[2] * np.cos(S[3]), S[2] * np.sin(S[3])])
        x4 = np.array([self.x[0], self.x[1],
                       self.x[2] * math.cos(self.x[3]), self.x[2] * math.sin(self.x[3])])
        D = Y - x4[:, None]
        P4 = D @ D.T / D.shape[1]
        # Variance floor for a stopped car
        w, V = np.linalg.eigh(0.5 * (P4 + P4.T))
        return x4, V @ np.diag(np.clip(w, 1e-4, None)) @ V.T

    @staticmethod
    def _sqrt_cov(P):
        try:
            return np.linalg.cholesky(P)
        except np.linalg.LinAlgError:
            w, V = np.linalg.eigh(0.5 * (P + P.T))
            return V @ np.diag(np.sqrt(np.clip(w, 0.0, None)))


TRACKERS = {"cv": KalmanTracker, "ctrv": CTRVTracker}


def make_tracker(params=None):
    params = dict(params or {})
    model = params.pop("model", "cv")
    if model not in TRACKERS:
        raise ValueError(f"unknown tracker model '{model}'. Available: {sorted(TRACKERS)}")
    return TRACKERS[model](**params)
