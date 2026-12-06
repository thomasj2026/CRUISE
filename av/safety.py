"""
Safety layer: a speed limit for the ego from LiDAR, the ego's planned path and the HD map.

Inputs are only what the car itself can know: its own pose and route (localization + map), raw
LiDAR points and vehicle detections from av/perception.py. CARLA ground truth of other actors is
never used.

Each tick, SafetyLayer.step() returns a SafetyDecision with:
  v_allow    the highest speed that is safe now (m/s); the controller drives at min(target, v_allow)
  emergency  brake as hard as possible
  reason     what limits the speed: clear | follow | obstacle | caution | yield | emergency

Three checks, all along the ego's route rather than straight ahead (so curves and turns work):

1. Path obstacles (LiDAR points). Points between 0.3 and 2.5 m above the road (road height from
   the route waypoints, so hills are not obstacles) inside a corridor around the route.
2. Following distance (vehicle tracks). Every detected vehicle gets a constant-velocity Kalman
   track (ObjectTracker). An obstacle on the path that is a tracked vehicle uses its speed along
   the path in a responsibility-sensitive-safety style distance:
       gap >= d_min + v t_react + v^2 / (2 b_comfort) - v_obj^2 / (2 b_obj)
   v_allow is the largest ego speed that satisfies it. An obstacle with no track counts as static.
3. Yielding (conflicts). Each clearly moving track off the ego's lane (speed >= min_object_speed
   and >= speed_sigma x its velocity std, seen for min_track_hits ticks) is predicted along its future
   paths for `horizon` s: map lane-following when a predictor is given and the vehicle drives
   along a lane, else a straight line (only if faster than min_unmapped_speed, or within the
   near field beside/ahead of the ego, e.g. a bus pulling out from the kerb). Tracks follow the
   object's box centre and remember its largest observed size, so long vehicles occupy the
   conflict zone for longer and reach further sideways. Where a
   predicted path comes within conflict_radius of the ego's path, the times each vehicle occupies
   that spot are compared; if they overlap (plus a margin), the ego stops before the conflict
   point. If it is already too close to stop comfortably it is committed and carries on; the
   path check still brakes if something is actually in the way.

Caution: a stopped or creeping (< large_max_speed) large vehicle (length >= large_length, e.g. a
bus at a stop) within large_clearance of the ego's corridor is passed at pass_large_speed: it may pull out into the
lane, and a conflict can only be predicted once it moves.

Emergency: stopping before a path obstacle needs more than b_emergency_trigger deceleration.
"""
import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from .tracking import KalmanTracker


# ------------------------------------------------------------------
# Geometry
# ------------------------------------------------------------------
def path_arclength(path_xy):
    path_xy = np.asarray(path_xy, dtype=float)
    seg = np.linalg.norm(np.diff(path_xy, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def project_to_path(points_xy, path_xy, s=None):
    """Project points onto a polyline. Returns (s_along, lateral_distance, segment_index, frac).
    Points beyond the ends are projected onto the end segments (s may be < 0 or > length)."""
    P = np.asarray(points_xy, dtype=float).reshape(-1, 2)
    A = np.asarray(path_xy, dtype=float)
    if s is None:
        s = path_arclength(A)
    if len(A) < 2 or len(P) == 0:
        n = len(P)
        return np.full(n, np.nan), np.full(n, np.inf), np.zeros(n, int), np.zeros(n)
    a, b = A[:-1], A[1:]
    d = b - a
    L2 = np.maximum(np.sum(d * d, axis=1), 1e-12)
    rel = P[:, None, :] - a[None, :, :]                       # (P, S, 2)
    u = np.sum(rel * d[None], axis=2) / L2[None]
    u_c = u.copy()
    u_c[:, 1:-1] = np.clip(u_c[:, 1:-1], 0.0, 1.0)            # inner segments: clamp
    u_c[:, 0] = np.minimum(u_c[:, 0], 1.0)                    # first segment extends backwards
    u_c[:, -1] = np.maximum(u_c[:, -1], 0.0)                  # last segment extends forwards
    if len(a) == 1:
        u_c[:, 0] = u[:, 0]
    closest = a[None] + u_c[..., None] * d[None]
    dist = np.linalg.norm(P[:, None, :] - closest, axis=2)
    k = np.argmin(dist, axis=1)
    idx = np.arange(len(P))
    frac = u_c[idx, k]
    seg_len = np.sqrt(L2[k])
    return s[k] + frac * seg_len, dist[idx, k], k, frac


def travel_time(distance, v0, v_max, accel=2.0):
    """Time to cover `distance` starting at v0, accelerating at `accel` up to v_max."""
    if distance <= 0:
        return 0.0
    v0 = max(v0, 0.0)
    v_max = max(v_max, v0, 0.1)
    d_acc = (v_max ** 2 - v0 ** 2) / (2 * accel)
    if distance <= d_acc:
        return (-v0 + math.sqrt(v0 ** 2 + 2 * accel * distance)) / accel
    return (v_max - v0) / accel + (distance - d_acc) / v_max


# ------------------------------------------------------------------
# Multi-object tracking of all detected vehicles (for the safety layer only)
# ------------------------------------------------------------------
@dataclass
class ObjectTrack:
    id: int
    kf: KalmanTracker
    hits: int = 1
    t_last: float = 0.0
    length: float = 4.6        # largest observed size, m (a bus stays a bus when seen end-on)
    width: float = 1.9

    @property
    def position(self):
        return self.kf.x[:2].copy()

    @property
    def velocity(self):
        return self.kf.x[2:].copy()

    @property
    def confirmed(self):
        return self.hits >= 4

    @property
    def velocity_std(self):
        """sqrt of the velocity covariance trace, m/s."""
        return float(math.sqrt(max(self.kf.P[2, 2] + self.kf.P[3, 3], 0.0)))


class ObjectTracker:
    """Constant-velocity Kalman tracks for every vehicle detection, greedy nearest-neighbour
    association in the world frame. A track is confirmed after 4 hits (only then is its velocity
    used) and deleted after max_age s without a detection."""

    def __init__(self, gate=2.5, gate_growth=4.0, max_age=1.0, accel_std=3.0):
        self.gate, self.gate_growth, self.max_age = float(gate), float(gate_growth), float(max_age)
        self.accel_std = float(accel_std)
        self.tracks: List[ObjectTrack] = []
        self._next_id = 0

    def reset(self):
        self.tracks, self._next_id = [], 0

    def step(self, t, detections_xy, sensor_xy, sizes=None):
        """detections_xy: (K, 2) world positions; sizes: optional (K, 2) observed (length, width)."""
        Z = np.asarray(detections_xy, dtype=float).reshape(-1, 2)
        S = None if sizes is None else np.asarray(sizes, dtype=float).reshape(-1, 2)
        for tr in self.tracks:
            tr.kf.predict(t)
        pairs = []
        for i, tr in enumerate(self.tracks):
            gate = self.gate + self.gate_growth * (t - tr.t_last)
            for j, z in enumerate(Z):
                d = float(np.linalg.norm(z - tr.kf.x[:2]))
                if d < gate:
                    pairs.append((d, i, j))
        used_t, used_d = set(), set()
        for d, i, j in sorted(pairs):
            if i in used_t or j in used_d:
                continue
            used_t.add(i)
            used_d.add(j)
            tr = self.tracks[i]
            tr.kf.update(Z[j], sensor_xy)
            tr.hits += 1
            tr.t_last = t
            if S is not None:
                tr.length, tr.width = max(tr.length, S[j, 0]), max(tr.width, S[j, 1])
        for j, z in enumerate(Z):
            if j not in used_d:
                kf = KalmanTracker(accel_std=self.accel_std, gate_prob=None, init_velocity_std=8.0)
                kf.initialize(z, t, sensor_xy)
                tr = ObjectTrack(self._next_id, kf, t_last=t)
                if S is not None:
                    tr.length, tr.width = max(tr.length, S[j, 0]), max(tr.width, S[j, 1])
                self.tracks.append(tr)
                self._next_id += 1
        self.tracks = [tr for tr in self.tracks if t - tr.t_last <= self.max_age]
        return self.tracks


# ------------------------------------------------------------------
# Safety layer
# ------------------------------------------------------------------
@dataclass
class Conflict:
    track_id: int
    track_xy: np.ndarray
    track_v: np.ndarray
    s_ego: float              # arc length of the conflict point along the ego path, m
    t_ego: tuple              # (enter, leave) s
    t_obj: tuple              # (enter, leave) s
    point: np.ndarray


@dataclass
class SafetyDecision:
    v_allow: float
    emergency: bool = False
    reason: str = "clear"
    obstacle_gap: Optional[float] = None        # m from the ego front to the nearest path obstacle
    obstacle_speed: Optional[float] = None      # its speed along the path, m/s
    conflicts: List[Conflict] = field(default_factory=list)
    yielding_to: Optional[int] = None
    committed: bool = False


class SafetyLayer:
    def __init__(self, front_offset=2.4, rear_offset=2.4, half_width=1.0, corridor_margin=0.4,
                 min_height=0.3, max_height=2.5, min_points=3, horizon_distance=60.0,
                 t_react=0.5, b_comfort=3.0, b_object=6.0, b_emergency_trigger=5.0, d_min=3.0,
                 conflict_radius=2.0, horizon=5.0, time_margin=1.0, min_object_speed=2.0,
                 min_unmapped_speed=4.0, near_field_lateral=8.0, near_field_ahead=30.0,
                 yield_hold=0.5, accel=2.0, own_lane_lateral=2.0, object_length=4.6,
                 min_track_hits=10, max_velocity_std=3.0, speed_sigma=1.0,
                 pass_large_speed=4.2, large_length=6.0, large_clearance=5.5, large_max_speed=4.0,
                 track=None):
        self.front_offset, self.rear_offset = float(front_offset), float(rear_offset)
        self.corridor = float(half_width) + float(corridor_margin)
        self.min_height, self.max_height = float(min_height), float(max_height)
        self.min_points = int(min_points)
        self.horizon_distance = float(horizon_distance)
        self.t_react, self.b_comfort, self.b_object = float(t_react), float(b_comfort), float(b_object)
        self.b_emergency_trigger, self.d_min = float(b_emergency_trigger), float(d_min)
        self.conflict_radius, self.horizon, self.time_margin = float(conflict_radius), float(horizon), float(time_margin)
        self.min_object_speed, self.yield_hold, self.accel = float(min_object_speed), float(yield_hold), float(accel)
        self.min_unmapped_speed = float(min_unmapped_speed)
        self.near_field_lateral, self.near_field_ahead = float(near_field_lateral), float(near_field_ahead)
        self.own_lane_lateral, self.object_length = float(own_lane_lateral), float(object_length)
        self.min_track_hits, self.max_velocity_std = int(min_track_hits), float(max_velocity_std)
        self.speed_sigma = float(speed_sigma)
        self.pass_large_speed, self.large_length = float(pass_large_speed), float(large_length)
        self.large_clearance, self.large_max_speed = float(large_clearance), float(large_max_speed)
        self.objects = ObjectTracker(**(track or {}))
        self._yield_until = -math.inf
        self._yield_s = None
        self._yield_id = None

    def reset(self):
        self.objects.reset()
        self._yield_until, self._yield_s, self._yield_id = -math.inf, None, None

    # --- speed from a stopping distance -------------------------------------------------
    def _v_for_gap(self, gap, v_obj=0.0):
        """Largest ego speed v with gap >= d_min + v t_react + v^2/(2 b_c) - v_obj^2/(2 b_obj)."""
        room = gap - self.d_min + max(v_obj, 0.0) ** 2 / (2 * self.b_object)
        if room <= 0:
            return 0.0
        b, tr = self.b_comfort, self.t_react
        return b * (-tr + math.sqrt(tr * tr + 2 * room / b))

    def _v_to_stop_within(self, distance):
        return math.sqrt(2 * self.b_comfort * max(distance, 0.0))

    # --- main entry -------------------------------------------------------------------------
    def step(self, t, ego_xy, ego_speed, path_xy, path_z=None, points_world=None,
             detections_xy=None, sensor_xy=None, detection_sizes=None,
             predict_paths: Optional[Callable] = None, v_target=None):
        """
        t              time, s
        ego_xy         ego reference point (vehicle origin), world
        ego_speed      m/s
        path_xy        (N, 2) planned path starting at/near the ego, world, ~2 m spacing
        path_z         (N,) road height along the path (filters out hills); None: use min_height
                       relative to the lowest point given
        points_world   (P, 3) LiDAR points in the world frame (ego points already removed)
        detections_xy  (K, 2) vehicle detections, world
        predict_paths  optional f(position, velocity, length) -> list of (M, 2) polylines that
                       the object may follow (e.g. map lanes); default: a straight line
        v_target       the speed the planner wants (used for the ego's arrival-time estimate)
        """
        ego_xy = np.asarray(ego_xy, dtype=float)[:2]
        sensor_xy = ego_xy if sensor_xy is None else np.asarray(sensor_xy, dtype=float)[:2]
        path = np.vstack([ego_xy, np.asarray(path_xy, dtype=float)[:, :2]])
        s = path_arclength(path)
        keep = s <= self.horizon_distance + 5.0
        keep[: 2] = True
        path, s = path[keep], s[keep]
        if path_z is not None:
            pz = np.asarray(path_z, dtype=float)
            pz = np.concatenate([[pz[0]], pz])[keep]
        else:
            pz = None
        v_target = ego_speed if v_target is None else v_target

        tracks = self.objects.step(t, detections_xy if detections_xy is not None else np.zeros((0, 2)),
                                   sensor_xy, detection_sizes)
        dec = SafetyDecision(v_allow=math.inf)

        # 1 + 2: obstacles on the path, with the speed of the matching vehicle track
        gap, v_obj = self._path_obstacle(points_world, path, s, pz, tracks)
        if gap is not None:
            dec.obstacle_gap, dec.obstacle_speed = gap, v_obj
            v = self._v_for_gap(gap, v_obj)
            if v < dec.v_allow:
                dec.v_allow, dec.reason = v, ("follow" if v_obj > 0.5 else "obstacle")
            closing = ego_speed - max(v_obj, 0.0)
            room = gap - 1.0
            if closing > 0.3 and (room <= 0 or (ego_speed ** 2 - max(v_obj, 0.0) ** 2) / (2 * room) > self.b_emergency_trigger):
                dec.emergency, dec.reason, dec.v_allow = True, "emergency", 0.0
                return dec

        # caution: pass stopped large vehicles (buses, trucks) next to our path slowly; they pull
        # out into the lane and hide whatever is in front of them
        v = self._caution_speed(tracks, path, s)
        if v < dec.v_allow:
            dec.v_allow, dec.reason = v, "caution"

        # 3: yield to vehicles whose predicted path crosses ours at the same time
        conflicts = self._conflicts(tracks, path, s, ego_speed, v_target, predict_paths)
        dec.conflicts = conflicts
        stop_s = None
        if conflicts:
            first = min(conflicts, key=lambda c: c.s_ego)
            stop_s, self._yield_id = first.s_ego, first.track_id
            self._yield_until = t + self.yield_hold
            self._yield_s = first.s_ego
        elif t < self._yield_until and self._yield_s is not None:
            stop_s = self._yield_s                     # hold briefly: avoid stop-go chatter
        if stop_s is not None:
            stop_gap = stop_s - self.conflict_radius - self.front_offset - 1.0
            if stop_gap < ego_speed ** 2 / (2 * self.b_emergency_trigger):
                dec.committed = True                   # too late to stop before it: clear it
            else:
                v = self._v_to_stop_within(stop_gap)
                if v < dec.v_allow:
                    dec.v_allow, dec.reason, dec.yielding_to = v, "yield", self._yield_id
        return dec

    # --- 1/2 -------------------------------------------------------------------------------
    def _path_obstacle(self, points_world, path, s, pz, tracks):
        if points_world is None or len(points_world) == 0:
            return None, 0.0
        P = np.asarray(points_world, dtype=float)
        lo, hi = path.min(axis=0) - self.corridor - 1.0, path.max(axis=0) + self.corridor + 1.0
        m = np.all((P[:, :2] >= lo) & (P[:, :2] <= hi), axis=1)
        P = P[m]
        if len(P) == 0:
            return None, 0.0
        sp, lat, k, frac = project_to_path(P[:, :2], path, s)
        inside = (lat < self.corridor) & (sp > self.front_offset) & (sp < s[-1])
        if pz is not None:
            road = pz[k] + frac * (pz[np.minimum(k + 1, len(pz) - 1)] - pz[k])
            h = P[:, 2] - road
        else:
            h = P[:, 2] - P[:, 2].min()
        inside &= (h > self.min_height) & (h < self.max_height)
        if inside.sum() < self.min_points:
            return None, 0.0
        order = np.sort(sp[inside])
        s_obs = float(order[self.min_points - 1])
        gap = s_obs - self.front_offset
        # speed along the path of the vehicle track at that obstacle, if any
        hit = P[inside][np.argsort(sp[inside])[self.min_points - 1], :2]
        v_obj = 0.0
        best = None
        for tr in tracks:
            d = float(np.linalg.norm(tr.position - hit))
            if tr.confirmed and d < 3.0 and (best is None or d < best[0]):
                best = (d, tr)
        if best is not None:
            seg = int(np.clip(np.searchsorted(s, s_obs) - 1, 0, len(path) - 2))
            u = path[seg + 1] - path[seg]
            u = u / max(np.linalg.norm(u), 1e-9)
            v_obj = float(best[1].velocity @ u)
        return gap, v_obj

    def _caution_speed(self, tracks, path, s):
        v_allow = math.inf
        for tr in tracks:
            # stopped or creeping (e.g. pulling out of a bus stop); a bus driving along is not a hazard
            if not tr.confirmed or tr.length < self.large_length or np.hypot(*tr.velocity) > self.large_max_speed:
                continue
            s0, lat, _, _ = project_to_path(tr.position[None], path, s)
            body_gap = lat[0] - tr.width / 2 - self.corridor        # its side to our corridor edge
            if body_gap > self.large_clearance or s0[0] < -tr.length / 2 or s0[0] - tr.length / 2 > 40.0:
                continue
            # be at pass_large_speed when our front reaches its rear end
            d = max(s0[0] - tr.length / 2 - self.front_offset, 0.0)
            v_allow = min(v_allow, math.sqrt(self.pass_large_speed ** 2 + 2 * self.b_comfort * d))
        return v_allow

    # --- 3 -----------------------------------------------------------------------------------
    def _conflicts(self, tracks, path, s, ego_speed, v_target, predict_paths):
        out = []
        if len(path) < 2:
            return out
        for tr in tracks:
            # only vehicles whose motion is known well enough to predict
            if tr.hits < self.min_track_hits or tr.velocity_std > self.max_velocity_std:
                continue
            p, v = tr.position, tr.velocity
            speed = float(np.hypot(*v))
            # clearly moving: a parked car's reference point slides as we pass it
            if speed < self.min_object_speed or speed < self.speed_sigma * tr.velocity_std:
                continue
            s0, lat0, k0, _ = project_to_path(p[None], path, s)
            # in our lane (ahead: the following check handles it; behind: their responsibility)
            if lat0[0] < self.own_lane_lateral:
                continue
            length = speed * self.horizon + self.conflict_radius
            paths = predict_paths(p, v, length) if predict_paths is not None else None
            near_field = (lat0[0] < self.near_field_lateral + tr.width / 2
                          and -tr.length < s0[0] < self.near_field_ahead)
            if not paths and speed < self.min_unmapped_speed and not near_field:
                continue                 # far, not driving along a lane, slow: too uncertain
            if not paths:
                n = max(2, int(length / 1.0) + 1)
                paths = [p[None] + np.linspace(0.0, length, n)[:, None] * (v / speed)[None]]
            for q in paths:
                c = self._first_conflict(q, speed, path, s, ego_speed, v_target, tr.length, tr.width)
                if c is not None:
                    c.track_id, c.track_xy, c.track_v = tr.id, p, v
                    out.append(c)
                    break
        return out

    def _first_conflict(self, q, speed, path, s, ego_speed, v_target, length=None, width=None):
        q = np.asarray(q, dtype=float)
        if len(q) < 2:
            return None
        sq = path_arclength(q)
        s_e, lat, _, _ = project_to_path(q, path, s)
        length = self.object_length if length is None else length
        # the track point is the object's centre: widen by how far its body reaches beyond a car's
        radius = self.conflict_radius + max(0.0, ((width or 1.9) - 1.9) / 2)
        near = (lat < radius) & (s_e > 0.0) & (s_e < s[-1])
        if not near.any():
            return None
        i = int(np.argmax(near))
        # object occupies the conflict zone from entering it until its tail has left it
        d_in = max(sq[i] - length / 2, 0.0)                   # its front reaches the zone
        exits = np.where(~near[i:])[0]
        d_out = sq[i + exits[0]] if len(exits) else sq[-1]
        t_obj = (d_in / speed, (d_out + length / 2) / speed)  # until its tail has left
        if t_obj[0] > self.horizon:
            return None
        se = float(s_e[i])
        e_in = max(se - self.conflict_radius - self.front_offset, 0.0)
        e_out = se + self.conflict_radius + self.rear_offset
        v_cruise = max(v_target, 3.0)
        t_ego = (travel_time(e_in, ego_speed, v_cruise, self.accel),
                 travel_time(e_out, ego_speed, v_cruise, self.accel))
        if t_obj[1] + self.time_margin < t_ego[0] or t_ego[1] + self.time_margin < t_obj[0]:
            return None
        return Conflict(track_id=-1, track_xy=None, track_v=None, s_ego=se, t_ego=t_ego, t_obj=t_obj, point=q[i].copy())
