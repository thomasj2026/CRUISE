"""
LiDAR perception: point cloud -> vehicle detections -> one target measurement.

Pipeline (one call to LidarTargetPerception.step per tick):
  1. LidarVehicleDetector   ground/ego removal, BEV grid clustering, box fit, vehicle-size gating
  2. SensorDegradation      optional limited FOV / range, detection dropout, extra position noise
  3. TargetAssociator       acquire a target ahead of the ego, then gated nearest-neighbour association

The output is a Measurement: `z` is the (x, y) position in the CARLA world frame of the target's
reference point (by default the centre of its rear face, see LidarVehicleDetector.reference),
or None when the target was not observed this tick (the tracker should then only predict).

Pure numpy, no carla import, so it can be unit tested without a server.

Frames:
  sensor frame  CARLA LiDAR local frame: x forward, y right, z up, metres.
  world frame   CARLA world frame. Pass the 4x4 sensor->world matrix, e.g.
                np.array(ego_transform.get_matrix()) @ np.array(mount_transform.get_matrix()).
"""
import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np


# ------------------------------------------------------------------
# Data types
# ------------------------------------------------------------------
@dataclass
class Detection:
    """One vehicle-like cluster. 2-D positions are (x, y) in the sensor frame unless noted."""
    center: np.ndarray            # reference point (detector `reference`, default rear face), before degradation
    centroid: np.ndarray          # mean of the cluster's points
    extent: np.ndarray            # observed (length, width) of the fitted box, length >= width
    yaw: float                    # box long-axis angle in the sensor frame, rad (180 deg ambiguous)
    z_top: float                  # highest point above the ground, m
    num_points: int
    measured: Optional[np.ndarray] = None   # center + injected noise (what the tracker sees)
    vehicle_center: Optional[np.ndarray] = None  # size-completed vehicle centre, sensor frame
    world: Optional[np.ndarray] = None      # `measured` in the world frame
    center_world: Optional[np.ndarray] = None  # `center` in the world frame (noise-free detector output)

    @property
    def range(self):
        return float(math.hypot(*self.center))

    @property
    def bearing(self):
        return float(math.atan2(self.center[1], self.center[0]))


@dataclass
class Measurement:
    """Result of one perception step for the tracked target."""
    t: float
    z: Optional[np.ndarray] = None          # (2,) world-frame target position, None if not observed
    z_sensor: Optional[np.ndarray] = None   # (2,) same, in the sensor frame
    detection: Optional[Detection] = None   # the associated detection
    acquired: bool = False                  # a target is currently being followed
    new_target: bool = False                # the target was (re)acquired this step
    detections_raw: List[Detection] = field(default_factory=list)   # detector output
    detections: List[Detection] = field(default_factory=list)       # after degradation + filtering

    @property
    def detected(self):
        return self.z is not None


# ------------------------------------------------------------------
# Geometry helpers
# ------------------------------------------------------------------
def transform_points(matrix, xy, z=0.0):
    """Apply a 4x4 homogeneous transform to (N, 2) or (2,) points. Returns the same shape."""
    xy = np.asarray(xy, dtype=float)
    single = xy.ndim == 1
    pts = np.atleast_2d(xy)
    h = np.column_stack([pts, np.full(len(pts), z), np.ones(len(pts))])
    out = (np.asarray(matrix, dtype=float) @ h.T).T[:, :2]
    return out[0] if single else out


def _grid_components(xy, cell):
    """Label points by 8-connected occupied cells of a BEV grid. Returns (labels, n_clusters)."""
    keys = np.floor(xy / cell).astype(np.int64)
    cells, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    cell_list = cells.tolist()
    index = {(a, b): i for i, (a, b) in enumerate(cell_list)}
    comp = np.full(len(cell_list), -1, dtype=np.int64)
    n = 0
    for start in range(len(cell_list)):
        if comp[start] >= 0:
            continue
        comp[start] = n
        stack = [start]
        while stack:
            cx, cy = cell_list[stack.pop()]
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    j = index.get((cx + dx, cy + dy))
                    if j is not None and comp[j] < 0:
                        comp[j] = n
                        stack.append(j)
        n += 1
    return comp[inv], n


_FIT_ANGLES = np.radians(np.arange(0.0, 90.0, 1.0))
_FIT_U = np.stack([np.cos(_FIT_ANGLES), np.sin(_FIT_ANGLES)])     # (2, A) candidate long axes
_FIT_V = np.stack([-np.sin(_FIT_ANGLES), np.cos(_FIT_ANGLES)])


def fit_box(xy, d0=0.05):
    """Rectangle fit for a partially visible vehicle (L-shape fitting, closeness criterion).

    For each candidate heading, every point is scored by how close it lies to the nearest box
    edge; the heading whose box edges hug the points best wins. Unlike a minimum-area fit this is
    not fooled by L-shaped views, whose diagonal box has the same area as the true one.
    (Zhang et al., "Efficient L-Shape Fitting for Vehicle Detection Using Laser Scanners", 2017.)

    Returns (box_center (2,), long_axis (2,), short_axis (2,), length, width).
    """
    c = xy.mean(axis=0)
    d = xy - c
    pu, pv = d @ _FIT_U, d @ _FIT_V                                   # (N, A)
    du = np.minimum(pu - pu.min(axis=0), pu.max(axis=0) - pu)
    dv = np.minimum(pv - pv.min(axis=0), pv.max(axis=0) - pv)
    score = (1.0 / np.maximum(np.minimum(du, dv), d0)).sum(axis=0)
    k = int(np.argmax(score))
    u, v = _FIT_U[:, k], _FIT_V[:, k]
    pu, pv = pu[:, k], pv[:, k]
    lu, lv = pu.max() - pu.min(), pv.max() - pv.min()
    center = c + u * (pu.max() + pu.min()) / 2 + v * (pv.max() + pv.min()) / 2
    if lu >= lv:
        return center, u, v, lu, lv
    return center, v, u, lv, lu


_MERGE_U = _FIT_U[:, ::5]   # 5 deg steps are enough for a yes/no size test
_MERGE_V = _FIT_V[:, ::5]


def fits_footprint(xy, max_length, max_width):
    """Is there a heading at which all points fit in a max_length x max_width rectangle?"""
    pu, pv = xy @ _MERGE_U, xy @ _MERGE_V
    lu, lv = np.ptp(pu, axis=0), np.ptp(pv, axis=0)
    return bool(np.any(((lu <= max_length) & (lv <= max_width)) | ((lv <= max_length) & (lu <= max_width))))


# ------------------------------------------------------------------
# 1. Detection
# ------------------------------------------------------------------
class LidarVehicleDetector:
    """Find vehicle-sized objects in one LiDAR sweep.

    Ground removal assumes locally flat road: a point is kept if its height above the ground
    plane under the car (z + mount_height) lies in (ground_clearance, max_height).

    reference: which point of the vehicle is reported as Detection.center (the measurement)
      "rear"      centre of the vehicle's end face nearest the sensor, i.e. the rear bumper of a
                  car ahead (default). Measured directly, so it has no vehicle-size bias; it is
                  also the point that defines the following gap.
      "center"    vehicle centre: the fitted box pushed away from the sensor to the nominal
                  vehicle size. Biased by (true length - nominal_length) / 2 for each car.
      "bbox"      centre of the box around the visible points (biased towards the sensor)
      "centroid"  mean of the visible points (biased towards the sensor)

    Fragments of one car (e.g. separate roof stripes when the LiDAR is mounted above roof height)
    are merged when their union still fits a vehicle footprint; see _merge_fragments.
    """

    def __init__(self, mount_height=2.5, ground_clearance=0.3, max_height=4.0, max_range=50.0,
                 ego_half_length=2.6, ego_half_width=1.2, cell_size=0.5, min_points=5,
                 min_length=0.7, max_length=7.0, max_width=3.0, min_top_height=0.9,
                 reference="rear", nominal_length=4.6, nominal_width=1.9,
                 heading_hint=0.0, merge_gap=3.5, merge_max_length=6.0):
        if reference not in ("rear", "center", "bbox", "centroid"):
            raise ValueError(f"unknown reference '{reference}'")
        self.mount_height = float(mount_height)
        self.ground_clearance = float(ground_clearance)
        self.max_height = float(max_height)
        self.max_range = float(max_range)
        self.ego_half_length = float(ego_half_length)
        self.ego_half_width = float(ego_half_width)
        self.cell_size = float(cell_size)
        self.min_points = int(min_points)
        self.min_length, self.max_length = float(min_length), float(max_length)
        self.max_width = float(max_width)
        self.min_top_height = float(min_top_height)
        self.reference = reference
        self.nominal_length, self.nominal_width = float(nominal_length), float(nominal_width)
        self.heading_hint = np.array([math.cos(heading_hint), math.sin(heading_hint)])
        self.merge_gap, self.merge_max_length = float(merge_gap), float(merge_max_length)

    def filter_points(self, points):
        """(N, >=3) sweep -> (M, 3) points that are above the ground, off the ego car and in range."""
        if points is None or len(points) == 0:
            return np.zeros((0, 3))
        p = np.asarray(points, dtype=float)[:, :3]
        h = p[:, 2] + self.mount_height
        r2 = p[:, 0] ** 2 + p[:, 1] ** 2
        ego = (np.abs(p[:, 0]) < self.ego_half_length) & (np.abs(p[:, 1]) < self.ego_half_width)
        keep = (h > self.ground_clearance) & (h < self.max_height) & (r2 < self.max_range ** 2) & ~ego
        return p[keep]

    def detect(self, points):
        p = self.filter_points(points)
        if len(p) < self.min_points:
            return []
        labels, n = _grid_components(p[:, :2], self.cell_size)
        order = np.argsort(labels, kind="stable")
        groups = np.split(p[order], np.cumsum(np.bincount(labels, minlength=n))[:-1])
        dets = []
        for cp in self._merge_fragments(groups):
            if len(cp) < self.min_points:
                continue
            det = self._make_detection(cp)
            if det is not None:
                dets.append(det)
        dets.sort(key=lambda d: d.range)
        return dets

    def _merge_fragments(self, groups):
        """Join clusters that are pieces of one vehicle.

        A LiDAR mounted above roof height sees a nearby car as its near face plus separate stripes
        on the roof, one per laser ring, often more than a grid cell apart. Without merging each
        stripe becomes a phantom vehicle behind the real one. Two clusters are merged when they are
        within merge_gap of each other and their union still fits a single vehicle footprint
        (length <= merge_max_length, width <= max_width).

        Only clusters with at least 2 points act as seeds that absorb neighbours, and candidates
        are pre-filtered with vectorized bounding-box tests, so scattered clutter stays cheap.
        """
        groups = list(groups)
        if len(groups) < 2:
            return groups
        lo = np.array([g[:, :2].min(axis=0) for g in groups])
        hi = np.array([g[:, :2].max(axis=0) for g in groups])
        alive = np.linalg.norm(hi - lo, axis=1) <= self.merge_max_length   # only vehicle-sized pieces
        counts = np.array([len(g) for g in groups])
        seeds = [i for i in np.argsort(-counts) if counts[i] >= 2 and alive[i]]
        dead = np.zeros(len(groups), dtype=bool)
        for i in seeds:
            if dead[i]:
                continue
            while True:
                gap = np.maximum(0.0, np.maximum(lo, lo[i]) - np.minimum(hi, hi[i]))
                span = np.maximum(hi, hi[i]) - np.minimum(lo, lo[i])
                cand = (alive & ~dead & (np.hypot(gap[:, 0], gap[:, 1]) <= self.merge_gap)
                        & (np.hypot(span[:, 0], span[:, 1]) <= self.merge_max_length + self.max_width))
                cand[i] = False
                merged_any = False
                for j in np.flatnonzero(cand):
                    a, b = groups[i][:, :2], groups[j][:, :2]
                    a, b = a[:: max(1, len(a) // 200)], b[:: max(1, len(b) // 200)]
                    if np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1).min()) > self.merge_gap:
                        continue
                    if not fits_footprint(np.vstack([a, b]), self.merge_max_length, self.max_width):
                        continue
                    groups[i] = np.vstack([groups[i], groups[j]])
                    lo[i], hi[i] = np.minimum(lo[i], lo[j]), np.maximum(hi[i], hi[j])
                    dead[j] = merged_any = True
                    break          # bounds changed: recompute candidates
                if not merged_any:
                    break
        return [g for g, d in zip(groups, dead) if not d]

    def _make_detection(self, cp):
        xy = cp[:, :2]
        z_top = float(cp[:, 2].max() + self.mount_height)
        if z_top < self.min_top_height:
            return None
        box_c, u, v, length, width = fit_box(xy)
        if not (self.min_length <= length <= self.max_length and width <= self.max_width):
            return None
        centroid = xy.mean(axis=0)
        vehicle_center, near_face, heading = self._complete(box_c, u, v, length, width)
        ref = {"rear": near_face, "center": vehicle_center, "bbox": box_c, "centroid": centroid}
        return Detection(center=ref[self.reference].copy(), centroid=centroid,
                         extent=np.array([length, width]), yaw=math.atan2(heading[1], heading[0]),
                         z_top=z_top, num_points=len(cp), vehicle_center=vehicle_center)

    def _complete(self, box_c, u, v, length, width):
        """Returns (vehicle_center, near_face, length_axis).

        vehicle_center  box pushed away from the sensor until it has the nominal vehicle size
        near_face       centre of the vehicle's end face nearest the sensor: along the length
                        axis it is the observed box edge (measured directly, no size assumption);
                        across it, the completed centre line
        """
        # Which box axis is the car's length? An assignment is possible only if the observed
        # extents fit inside the nominal car. Rear face + a roof stripe can look like a ~2 x 1.6 m
        # blob that fits either way; then assume the car is parallel to `heading_hint`
        # (sensor frame, default: same direction as the ego), the usual case for traffic ahead.
        def fits(observed, nom):
            return observed <= 1.15 * nom + 0.3
        along_u = fits(length, self.nominal_length) and fits(width, self.nominal_width)
        across_u = fits(length, self.nominal_width) and fits(width, self.nominal_length)
        if along_u and across_u:
            along_u = abs(float(u @ self.heading_hint)) >= abs(float(v @ self.heading_hint))
        if along_u or not across_u:
            (a, obs_a), (b, obs_b) = (u, length), (v, width)
        else:
            (a, obs_a), (b, obs_b) = (v, width), (u, length)

        def push(axis, observed, nom):
            """Shift towards the unseen side, which faces away from the sensor."""
            sign = 1.0 if float(axis @ box_c) >= 0.0 else -1.0
            return sign * axis * max(0.0, nom - observed) / 2.0, sign

        shift_a, sign_a = push(a, obs_a, self.nominal_length)
        shift_b, _ = push(b, obs_b, self.nominal_width)
        vehicle_center = box_c + shift_a + shift_b
        near_face = box_c - sign_a * a * obs_a / 2.0 + shift_b
        return vehicle_center, near_face, a


# ------------------------------------------------------------------
# 2. Degradation (simulated sensing limits on top of CARLA's own LiDAR model)
# ------------------------------------------------------------------
class SensorDegradation:
    """Simulated sensing limits and noise, applied to detections on top of CARLA's own LiDAR.

    Limits:      fov_deg, max_range (hard cut-offs).
    Misses:      dropout_prob            independent chance a detection is lost each tick
                 detect_range50, detect_width
                                         range-dependent detection probability, a logistic
                                         p(r) = 1 / (1 + exp((r - detect_range50) / detect_width));
                                         detect_range50: 0 turns a preset's falloff off
                 burst_rate, burst_duration
                                         bursty outages (two-state Gilbert-Elliott channel): an
                                         outage starts at burst_rate per second and lasts
                                         burst_duration s on average; during it every detection
                                         is lost (e.g. spray, glare, an occluding truck)
    Noise:       position_std            isotropic Gaussian, m
                 radial_std              along the line of sight, m
                 bearing_std             across it, rad (so the noise grows with range)
    level:       none | low | medium | high, a preset of the above (NOISE_LEVELS); any parameter
                 given explicitly overrides the preset.
    weather:     dict of the same effects from the environment (av/weather.py), stacked on top:
                 noise stds add in quadrature, dropouts and range falloffs multiply, outage
                 rates add. So a noise level and a weather condition combine instead of one
                 replacing the other.

    detection_probability(r, bearing) is the FOV model used for planning: 0 outside fov_deg or
    beyond max_range, else (1 - dropout) times the range falloffs (outages not included).

    covariance(z, sensor_xy) is the covariance of the injected position noise for a measurement:
    pass it to the tracker (extra_cov) so the filter knows about it. All randomness comes from
    `seed` for repeatable trials. Defaults leave detections untouched.
    """

    NOISE_LEVELS = {
        "none":   {},
        "low":    dict(radial_std=0.05, bearing_std=0.005, dropout_prob=0.05,
                       burst_rate=0.05, burst_duration=0.5),
        "medium": dict(radial_std=0.15, bearing_std=0.01, dropout_prob=0.15,
                       burst_rate=0.1, burst_duration=1.0, detect_range50=25.0, detect_width=2.0),
        "high":   dict(radial_std=0.3, bearing_std=0.02, dropout_prob=0.3,
                       burst_rate=0.2, burst_duration=1.5, detect_range50=18.0, detect_width=2.0),
    }

    def __init__(self, fov_deg=360.0, max_range=None, dropout_prob=None, position_std=None, seed=None,
                 radial_std=None, bearing_std=None, detect_range50=None, detect_width=None,
                 burst_rate=None, burst_duration=None, level="none", weather=None):
        if level not in self.NOISE_LEVELS:
            raise ValueError(f"unknown degradation level '{level}'. Available: {sorted(self.NOISE_LEVELS)}")
        preset = self.NOISE_LEVELS[level]
        pick = lambda name, value, default: float(value if value is not None else preset.get(name, default))
        self.level = level
        self.fov_deg = float(fov_deg)
        self.max_range = None if max_range is None else float(max_range)
        self.dropout_prob = pick("dropout_prob", dropout_prob, 0.0)
        self.position_std = pick("position_std", position_std, 0.0)
        self.radial_std = pick("radial_std", radial_std, 0.0)
        self.bearing_std = pick("bearing_std", bearing_std, 0.0)
        r50 = detect_range50 if detect_range50 is not None else preset.get("detect_range50")
        self.detect_range50 = None if (r50 is None or float(r50) <= 0) else float(r50)   # 0: off
        self.detect_width = pick("detect_width", detect_width, 2.0)
        self.burst_rate = pick("burst_rate", burst_rate, 0.0)
        self.burst_duration = pick("burst_duration", burst_duration, 1.0)
        # range falloffs as a list, so the weather's can be stacked on the level's
        self.falloffs = [] if self.detect_range50 is None else [(self.detect_range50, self.detect_width)]
        self.weather = dict(weather or {})
        if self.weather:
            self._stack(self.weather)
        self.rng = np.random.default_rng(seed)
        self.in_burst = False
        self._t = None

    def _stack(self, w):
        unknown = set(w) - {"dropout_prob", "position_std", "radial_std", "bearing_std",
                            "detect_range50", "detect_width", "burst_rate", "burst_duration"}
        if unknown:
            raise ValueError(f"unknown weather sensor effects {sorted(unknown)}")
        self.dropout_prob = 1.0 - (1.0 - self.dropout_prob) * (1.0 - float(w.get("dropout_prob", 0.0)))
        for k in ("position_std", "radial_std", "bearing_std"):
            setattr(self, k, math.hypot(getattr(self, k), float(w.get(k, 0.0))))
        if w.get("detect_range50"):
            self.falloffs.append((float(w["detect_range50"]), float(w.get("detect_width", 2.0))))
        rate = float(w.get("burst_rate", 0.0))
        if rate > 0:
            # combined outage channel: rates add, mean duration weighted by rate
            dur = float(w.get("burst_duration", 1.0))
            total = self.burst_rate + rate
            self.burst_duration = (self.burst_rate * self.burst_duration + rate * dur) / total
            self.burst_rate = total

    def visible(self, xy):
        """Is a sensor-frame point inside the simulated FOV and range?"""
        r = math.hypot(xy[0], xy[1])
        if self.max_range is not None and r > self.max_range:
            return False
        if self.fov_deg < 360.0 and abs(math.degrees(math.atan2(xy[1], xy[0]))) > self.fov_deg / 2:
            return False
        return True

    def in_fov(self, r, bearing=None):
        """Inside max_range and, if a bearing (rad, sensor frame, 0 = ahead) is given, fov_deg."""
        if self.max_range is not None and r > self.max_range:
            return False
        if bearing is not None and self.fov_deg < 360.0 and abs(math.degrees(bearing)) > self.fov_deg / 2:
            return False
        return True

    def detection_probability(self, r, bearing=None):
        """Probability that a vehicle at range r (m) and bearing (rad, sensor frame; None: not
        checked) is detected: the FOV / range limits, dropout and range falloffs (outages, which
        come in bursts, are not included)."""
        if not self.in_fov(r, bearing):
            return 0.0
        p = 1.0 - self.dropout_prob
        for r50, width in self.falloffs:
            p *= 1.0 / (1.0 + math.exp((r - r50) / max(width, 1e-6)))
        return p

    def noise_std(self, r):
        """(radial, tangential) std of the injected position noise at range r, m."""
        return (math.hypot(self.position_std, self.radial_std),
                math.hypot(self.position_std, r * self.bearing_std))

    def covariance(self, z, sensor_xy):
        """2x2 world-frame covariance of the injected noise for a measurement z seen from sensor_xy."""
        los = np.asarray(z, dtype=float)[:2] - np.asarray(sensor_xy, dtype=float)[:2]
        r = float(np.hypot(*los))
        sr, st = self.noise_std(r)
        if r < 1e-6:
            return max(sr, st) ** 2 * np.eye(2)
        u = los / r
        rot = np.array([[u[0], -u[1]], [u[1], u[0]]])
        return rot @ np.diag([sr ** 2, st ** 2]) @ rot.T

    def _update_burst(self, t):
        """Advance the outage channel to time t (continuous-time two-state Markov chain)."""
        if self.burst_rate <= 0.0:
            return
        dt = 0.05 if (t is None or self._t is None) else max(0.0, t - self._t)
        self._t = t
        if self.in_burst:
            if self.rng.random() < 1.0 - math.exp(-dt / max(self.burst_duration, 1e-6)):
                self.in_burst = False
        elif self.rng.random() < 1.0 - math.exp(-dt * self.burst_rate):
            self.in_burst = True

    def apply(self, detections, t=None):
        self._update_burst(t)
        out = []
        for d in detections:
            if not self.visible(d.center):
                continue
            if self.in_burst:
                continue
            r = float(np.hypot(*d.center))
            p = self.detection_probability(r)          # FOV already checked by visible()
            if p < 1.0 and self.rng.random() >= p:
                continue
            sr, st = self.noise_std(r)
            noise = np.zeros(2)
            if sr > 0 or st > 0:
                u = d.center / max(r, 1e-6)
                n = self.rng.normal(0.0, 1.0, 2) * (sr, st)
                noise = n[0] * u + n[1] * np.array([-u[1], u[0]])
            d.measured = d.center + noise
            out.append(d)
        return out


# ------------------------------------------------------------------
# 3. Target selection and association
# ------------------------------------------------------------------
class TargetAssociator:
    """Pick one target and follow it between ticks.

    Acquisition: the nearest detection in a corridor ahead of the ego (sensor frame:
    acquire_min_x < x < acquire_max_x, |y| < acquire_half_width).
    Association: nearest detection (world frame) to the predicted position, within a gate.
    With a tracker prediction and its covariance (predicted_world, predicted_cov) the gate is
    statistical: squared Mahalanobis distance through (predicted_cov + meas_std^2 I) below
    chi2_gate, so it widens exactly as the tracker's uncertainty grows while the target is
    missed; detections closer than min_gate are always admissible and none beyond max_gate.
    Without a covariance the gate is a radius `gate` growing by gate_growth m/s while missed,
    around the tracker's prediction or the associator's own constant-velocity guess.
    After lost_timeout seconds without a measurement the target is dropped and re-acquired.
    """

    def __init__(self, acquire_min_x=3.0, acquire_max_x=40.0, acquire_half_width=2.0,
                 gate=2.5, gate_growth=3.0, max_gate=8.0, lost_timeout=3.0, velocity_smoothing=0.3,
                 chi2_gate=13.8, min_gate=1.0, meas_std=0.3):
        self.acquire_min_x, self.acquire_max_x = float(acquire_min_x), float(acquire_max_x)
        self.acquire_half_width = float(acquire_half_width)
        self.gate, self.gate_growth, self.max_gate = float(gate), float(gate_growth), float(max_gate)
        self.lost_timeout = float(lost_timeout)
        self.alpha = float(velocity_smoothing)
        self.chi2_gate, self.min_gate, self.meas_std = float(chi2_gate), float(min_gate), float(meas_std)
        self.reset()

    def reset(self):
        self.acquired = False
        self.last_world = None
        self.last_t = None
        self.velocity = np.zeros(2)

    def predict(self, t):
        if not self.acquired:
            return None
        return self.last_world + self.velocity * (t - self.last_t)

    def step(self, detections, t, predicted_world=None, predicted_cov=None):
        """Returns (detection or None, new_target)."""
        new_target = False
        if self.acquired and t - self.last_t > self.lost_timeout:
            self.reset()
        if not self.acquired:
            det = self._acquire(detections)
            if det is None:
                return None, False
            self.acquired, new_target = True, True
            self.last_world, self.last_t, self.velocity = det.world.copy(), t, np.zeros(2)
            return det, new_target

        pred = predicted_world if predicted_world is not None else self.predict(t)
        best, best_d = None, math.inf
        if predicted_world is not None and predicted_cov is not None:
            S_inv = np.linalg.inv(np.asarray(predicted_cov, dtype=float) + self.meas_std ** 2 * np.eye(2))
            for d in detections:
                r = d.world - pred
                dist, m2 = float(np.linalg.norm(r)), float(r @ S_inv @ r)
                if dist <= self.max_gate and (m2 <= self.chi2_gate or dist <= self.min_gate) and m2 < best_d:
                    best, best_d = d, m2
        else:
            gate = min(self.max_gate, self.gate + self.gate_growth * max(0.0, t - self.last_t))
            best_d = gate
            for d in detections:
                dist = float(np.linalg.norm(d.world - pred))
                if dist < best_d:
                    best, best_d = d, dist
        if best is not None:
            dt = t - self.last_t
            if dt > 1e-6:
                v = (best.world - self.last_world) / dt
                speed = float(np.linalg.norm(v))
                if speed > 40.0:
                    v *= 40.0 / speed
                self.velocity = (1 - self.alpha) * self.velocity + self.alpha * v
            self.last_world, self.last_t = best.world.copy(), t
        return best, new_target

    def _acquire(self, detections):
        cands = [d for d in detections
                 if self.acquire_min_x < d.measured[0] < self.acquire_max_x
                 and abs(d.measured[1]) < self.acquire_half_width]
        return min(cands, key=lambda d: d.measured[0]) if cands else None


# ------------------------------------------------------------------
# Full pipeline
# ------------------------------------------------------------------
class LidarTargetPerception:
    """detect -> degrade -> (optional filter) -> associate. One instance per run."""

    def __init__(self, detector=None, degradation=None, associator=None):
        self.detector = detector or LidarVehicleDetector()
        self.degradation = degradation or SensorDegradation()
        self.associator = associator or TargetAssociator()

    @classmethod
    def from_params(cls, params=None, mount_height=None, seed=None):
        """Build from a config dict: {detector: {...}, degradation: {...}, association: {...}}."""
        params = params or {}
        det_p = dict(params.get("detector") or {})
        if mount_height is not None:
            det_p.setdefault("mount_height", mount_height)
        deg_p = dict(params.get("degradation") or {})
        deg_p.setdefault("seed", seed)
        return cls(LidarVehicleDetector(**det_p), SensorDegradation(**deg_p),
                   TargetAssociator(**(params.get("association") or {})))

    def reset(self):
        self.associator.reset()

    def step(self, points, sensor_to_world, t, predicted_world=None, predicted_cov=None,
             detection_filter: Optional[Callable[[Detection], bool]] = None):
        """Process one sweep.

        points           (N, 4) LiDAR points in the sensor frame
        sensor_to_world  4x4 matrix for this sweep
        t                timestamp, s
        predicted_world  optional (2,) tracker prediction used for gating
        predicted_cov    optional (2, 2) covariance of that prediction (statistical gate)
        detection_filter optional predicate on a Detection (world fields set), e.g. an on-road check
        """
        M = np.asarray(sensor_to_world, dtype=float)
        raw = self.detector.detect(points)
        for d in raw:
            d.center_world = transform_points(M, d.center)
        dets = self.degradation.apply(raw, t)
        for d in dets:
            d.world = transform_points(M, d.measured)
        if detection_filter is not None:
            dets = [d for d in dets if detection_filter(d)]

        det, new_target = self.associator.step(dets, t, predicted_world, predicted_cov)
        m = Measurement(t=t, acquired=self.associator.acquired, new_target=new_target,
                        detections_raw=raw, detections=dets)
        if det is not None:
            m.detection, m.z, m.z_sensor = det, det.world.copy(), det.measured.copy()
        return m
