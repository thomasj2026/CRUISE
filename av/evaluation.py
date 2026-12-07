"""
Evaluation-only ground truth. Nothing here is fed back into perception, tracking or control.

PerceptionLogger writes one CSV row per tick comparing the perception Measurement with the
CARLA ground-truth state of the target vehicle. gt_x, gt_y is the ground truth of the detector's
reference point (by default the centre of the end face nearest the sensor; gt_ref says whether
that is the rear or front); gt_cx, gt_cy is the bounding-box centre. Analyse it with scripts/characterize_perception.py.

status column (why the target was or wasn't measured this tick):
  ok                 measured, and the measurement is within `match_radius` of the true target
  wrong_target       measured, but the measurement is far from the true target
  out_of_range       true target beyond the (simulated) sensor range
  out_of_fov         true target outside the simulated field of view
  outage             the detector found it, but a simulated burst outage removed every detection
  dropout            the detector found it, but the simulated (range-dependent) dropout removed it
  filtered           the detector found it, but the detection filter (e.g. on-road check) removed it
  missed_association the detector found it and it survived degradation, but was not associated
  not_detected       in range and FOV but no detection near it (occluded / too few points)
  not_acquired       no target selected yet

kf_* columns: the Kalman filter estimate, its covariance, and its error against ground truth.
kf_nees is the normalized estimation error squared e' P^-1 e over [x, y, vx, vy]; for a
consistent filter (P matches the real error) it averages 4 (kf_nees_pos: 2). The true velocity
is that of the reference point (gt_ref_vx/vy), which in a turn differs from the actor's
get_velocity() by omega x r; omega (gt_yaw_rate_dps) comes from finite differences of the yaw.
"""
import csv
import math
import os

import numpy as np

import carla

from .perception import transform_points
from .tracking import wrap_angle as wrap

FIELDS = [
    "step", "frame", "t", "ego_x", "ego_y", "ego_yaw_deg", "ego_speed", "ego_aeb", "ego_red_light",
    "target_is_lead",
    # evaluation-only ground truth of the scripted lead vehicle (whatever is being tracked)
    "lead_alive", "lead_range", "lead_bearing_deg", "lead_in_fov", "lead_points", "lead_occluder",
    # evaluation-only ego localization error (pose_noise condition)
    "pose_err_x", "pose_err_y", "pose_err_yaw_deg",
    "target_id", "gt_ref", "gt_x", "gt_y", "gt_cx", "gt_cy", "gt_length", "gt_vx", "gt_vy", "gt_speed", "gt_sx", "gt_sy", "gt_range", "gt_bearing_deg",
    "status", "detected", "new_target",
    "z_x", "z_y", "z_sx", "z_sy", "raw_x", "raw_y",
    "err_x", "err_y", "err_radial", "err_tangential", "raw_err_x", "raw_err_y",
    "num_points", "obs_length", "obs_width", "n_raw", "n_det",
    # Kalman filter (av/tracking.py)
    "kf_init", "kf_updated", "kf_rejected", "kf_nis", "kf_time_since_update",
    "kf_x", "kf_y", "kf_vx", "kf_vy", "kf_pxx", "kf_pyy", "kf_pxy", "kf_vxx", "kf_vyy",
    "kf_trace_pos", "kf_trace_vel",
    "kf_err_x", "kf_err_y", "kf_err_vx", "kf_err_vy", "kf_nees", "kf_nees_pos",
    "kf_model", "kf_speed", "kf_heading_deg", "kf_yaw_rate_dps", "kf_yaw_rate_std_dps",
    "gt_yaw_deg", "gt_yaw_rate_dps", "gt_ref_vx", "gt_ref_vy", "kf_err_heading_deg", "kf_err_yaw_rate_dps",
]


def actor_center(actor):
    """World (x, y, z) of the centre of an actor's bounding box."""
    b = actor.bounding_box.location
    # Transform.transform() modifies its argument in place, so pass a copy.
    c = actor.get_transform().transform(carla.Location(b.x, b.y, b.z))
    return np.array([c.x, c.y, c.z])


def actor_reference(actor, reference, sensor_xy):
    """Ground truth for the detector's reference point. Returns (world (x, y), name).

    "rear": centre of the bounding-box end face nearest the sensor ("rear" for a car ahead driving
    away, "front" for one facing the ego). Any other reference is compared with the box centre.
    """
    c = actor_center(actor)[:2]
    if reference != "rear":
        return c, "center"
    f = actor.get_transform().get_forward_vector()
    f = np.array([f.x, f.y]) / max(math.hypot(f.x, f.y), 1e-9)
    ext = actor.bounding_box.extent.x
    rear, front = c - f * ext, c + f * ext
    s = np.asarray(sensor_xy, dtype=float)
    if np.linalg.norm(rear - s) <= np.linalg.norm(front - s):
        return rear, "rear"
    return front, "front"


SAFETY_FIELDS = [
    "step", "t", "ego_x", "ego_y", "ego_speed", "v_target", "v_allow", "reason", "emergency",
    "committed", "yielding_to", "obstacle_gap", "obstacle_speed", "n_tracks", "n_conflicts",
    "red_light", "collisions", "ego_ran_red", "lead_ran_red",
    "ctrl_mode", "ctrl_v_cmd", "ctrl_accel", "ctrl_pred_trace", "ctrl_range_end", "ctrl_ms",
    "conflict_x", "conflict_y", "conflict_obj_x", "conflict_obj_y", "conflict_obj_vx", "conflict_obj_vy",
    "conflict_s", "conflict_t_ego", "conflict_t_obj",
    # evaluation-only ground truth
    "gt_nearest_id", "gt_nearest_dist", "gt_nearest_fwd", "gt_nearest_right", "gt_nearest_vfwd",
    "gt_nearest_vright", "trk_near_gt_dist", "trk_near_gt_vfwd", "trk_near_gt_vright",
    "trk_near_gt_hits", "trk_near_gt_vstd",
    "gt_conflict_obj_type", "gt_conflict_obj_dist", "gt_conflict_obj_vfwd", "gt_conflict_obj_vright",
    "gt_lead_id", "gt_lead_gap", "gt_lead_closing", "gt_lead_ttc",
]


class SafetyLogger:
    """One row per tick: the safety layer's decision plus evaluation-only ground truth.

    gt_nearest_dist  centre distance to the nearest other vehicle, m
    gt_lead_*        the nearest vehicle ahead of the ego within 1.8 m of its heading line:
                     bumper-to-bumper gap (m), closing speed (m/s, + = approaching) and
                     time to collision gap / closing (s, only when closing)
    collisions       collision events reported by the collision sensor(s) this tick
    """

    def __init__(self, path, world, ego, sensors=None):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path, self.world, self.ego = path, world, ego
        self.collision_sensors = [n for n, s in (sensors or {}).items() if getattr(s, "type", "") == "collision"]
        self._f = open(path, "w", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._f, fieldnames=SAFETY_FIELDS)
        self._w.writeheader()
        self.rows = 0

    def log(self, step, obs, decision, v_target, n_tracks, red_light=False, tracks=None, extra=None):
        e = obs["ego"]
        row = {"step": step, "t": round(obs["timestamp"], 4), "ego_x": e["x"], "ego_y": e["y"],
               "ego_speed": e["speed"], "v_target": v_target, "red_light": int(bool(red_light)),
               "n_tracks": n_tracks,
               "collisions": sum(len(obs["sensors"].get(n) or []) for n in self.collision_sensors),
               **(extra or {})}
        if decision is not None:
            row.update(v_allow=None if math.isinf(decision.v_allow) else decision.v_allow,
                       reason=decision.reason, emergency=int(decision.emergency),
                       committed=int(decision.committed), yielding_to=decision.yielding_to,
                       obstacle_gap=decision.obstacle_gap, obstacle_speed=decision.obstacle_speed,
                       n_conflicts=len(decision.conflicts))
            if decision.conflicts:
                c = min(decision.conflicts, key=lambda c: c.s_ego)
                row.update(conflict_x=c.point[0], conflict_y=c.point[1], conflict_obj_x=c.track_xy[0],
                           conflict_obj_y=c.track_xy[1], conflict_obj_vx=c.track_v[0],
                           conflict_obj_vy=c.track_v[1], conflict_s=c.s_ego,
                           conflict_t_ego=f"{c.t_ego[0]:.1f}-{c.t_ego[1]:.1f}",
                           conflict_t_obj=f"{c.t_obj[0]:.1f}-{c.t_obj[1]:.1f}")
        row.update(self._ground_truth(e, tracks or []))
        if decision is not None and decision.conflicts:
            row.update(self._conflict_truth(e, min(decision.conflicts, key=lambda c: c.s_ego)))
        self._w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
        self.rows += 1
        if self.rows % 100 == 0:
            self._f.flush()

    def _ground_truth(self, e, tracks):
        tf = e["transform"]
        yaw = math.radians(tf.rotation.yaw)
        u = np.array([math.cos(yaw), math.sin(yaw)])
        p = np.array([tf.location.x, tf.location.y])
        v_ego = np.array(e["velocity"][:2])
        ext = self.ego.bounding_box.extent.x
        out, nearest, lead = {}, None, None
        for a in self.world.get_actors().filter("vehicle.*"):
            if a.id == self.ego.id:
                continue
            c = actor_center(a)[:2]
            d = float(np.linalg.norm(c - p))
            if nearest is None or d < nearest[0]:
                nearest = (d, a.id)
            rel = c - p
            ahead, lateral = float(rel @ u), float(abs(rel[0] * u[1] - rel[1] * u[0]))
            if ahead > 0 and lateral < 1.8:
                gap = ahead - ext - a.bounding_box.extent.x
                if lead is None or gap < lead[0]:
                    va = a.get_velocity()
                    closing = float((v_ego - np.array([va.x, va.y])) @ u)
                    lead = (gap, a.id, closing)
        if nearest is not None:
            out.update(gt_nearest_id=nearest[1], gt_nearest_dist=nearest[0])
            a = self.world.get_actor(nearest[1])
            if a is not None:
                c = actor_center(a)[:2]
                rel, va = c - p, a.get_velocity()
                vr = np.array([va.x, va.y])
                to_ego = lambda w: (float(w @ u), float(-w[0] * u[1] + w[1] * u[0]))   # (fwd, right)
                (out["gt_nearest_fwd"], out["gt_nearest_right"]) = to_ego(rel)
                (out["gt_nearest_vfwd"], out["gt_nearest_vright"]) = to_ego(vr)
                # what the safety layer's object tracker believes about this vehicle (diagnostics)
                best = None
                for tr in tracks:
                    d = float(np.linalg.norm(tr.position - c))
                    if d < 4.0 and (best is None or d < best[0]):
                        best = (d, tr)
                if best is not None:
                    d, tr = best
                    out["trk_near_gt_dist"] = d
                    (out["trk_near_gt_vfwd"], out["trk_near_gt_vright"]) = to_ego(tr.velocity)
                    out["trk_near_gt_hits"], out["trk_near_gt_vstd"] = tr.hits, tr.velocity_std
        if lead is not None:
            gap, aid, closing = lead
            out.update(gt_lead_id=aid, gt_lead_gap=gap, gt_lead_closing=closing)
            if closing > 0.1:
                out["gt_lead_ttc"] = max(gap, 0.0) / closing
        return out

    def _conflict_truth(self, e, c):
        """Ground truth of the actor (vehicle or walker) nearest the object yielded to."""
        yaw = math.radians(e["transform"].rotation.yaw)
        u = np.array([math.cos(yaw), math.sin(yaw)])
        best = None
        for a in self.world.get_actors():
            if a.id == self.ego.id or not (a.type_id.startswith("vehicle.") or a.type_id.startswith("walker.")):
                continue
            d = float(np.linalg.norm(actor_center(a)[:2] - c.track_xy))
            if best is None or d < best[0]:
                best = (d, a)
        if best is None:
            return {}
        d, a = best
        v = a.get_velocity()
        w = np.array([v.x, v.y])
        return {"gt_conflict_obj_type": a.type_id, "gt_conflict_obj_dist": d,
                "gt_conflict_obj_vfwd": float(w @ u), "gt_conflict_obj_vright": float(-w[0] * u[1] + w[1] * u[0])}

    def close(self):
        if not self._f.closed:
            self._f.close()


class PerceptionLogger:
    def __init__(self, path, degradation=None, reference="rear", match_radius=2.5):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self.degradation = degradation
        self.reference = reference
        self.match_radius = float(match_radius)
        self._f = open(path, "w", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._f, fieldnames=FIELDS)
        self._w.writeheader()
        self.rows = 0
        self._prev_yaw = None     # (actor id, t, yaw rad) for a finite-difference yaw rate

    def _yaw_rate(self, target, t, yaw):
        """Ground-truth yaw rate (rad/s) by finite differences of the actor's yaw."""
        prev, self._prev_yaw = self._prev_yaw, (target.id, t, yaw)
        if prev is None or prev[0] != target.id or t <= prev[1]:
            return None
        return math.atan2(math.sin(yaw - prev[2]), math.cos(yaw - prev[2])) / (t - prev[1])

    def log(self, step, obs, meas, target, sensor_to_world, estimate=None, extra=None):
        """target: the carla.Actor believed to be the tracked vehicle, or None.
        estimate: the Kalman filter's TrackEstimate for this tick, or None.
        extra: optional dict of additional FIELDS columns (e.g. target_is_lead)."""
        e = obs["ego"]
        row = {"step": step, "frame": obs["frame"], "t": round(obs["timestamp"], 4),
               "ego_x": e["x"], "ego_y": e["y"], "ego_yaw_deg": e["yaw"], "ego_speed": e["speed"],
               "detected": int(meas.detected), "new_target": int(meas.new_target),
               "n_raw": len(meas.detections_raw), "n_det": len(meas.detections), **(extra or {})}

        if meas.detected:
            d = meas.detection
            row.update(z_x=meas.z[0], z_y=meas.z[1], z_sx=meas.z_sensor[0], z_sy=meas.z_sensor[1],
                       raw_x=d.center_world[0], raw_y=d.center_world[1], num_points=d.num_points,
                       obs_length=d.extent[0], obs_width=d.extent[1])

        if estimate is not None:
            x, P = estimate.x, estimate.P
            row.update(kf_init=int(estimate.initialized), kf_updated=int(estimate.updated),
                       kf_rejected=int(estimate.rejected), kf_nis=estimate.nis,
                       kf_time_since_update=estimate.time_since_update,
                       kf_x=x[0], kf_y=x[1], kf_vx=x[2], kf_vy=x[3],
                       kf_pxx=P[0, 0], kf_pyy=P[1, 1], kf_pxy=P[0, 1], kf_vxx=P[2, 2], kf_vyy=P[3, 3],
                       kf_trace_pos=estimate.trace_position, kf_trace_vel=estimate.trace_velocity,
                       kf_model=estimate.model, kf_speed=estimate.speed,
                       kf_heading_deg=math.degrees(estimate.heading))
            if estimate.yaw_rate is not None:
                row.update(kf_yaw_rate_dps=math.degrees(estimate.yaw_rate),
                           kf_yaw_rate_std_dps=math.degrees(math.sqrt(estimate.state_cov[4, 4])))

        if target is None or not target.is_alive:
            row["status"] = "not_acquired" if not meas.acquired else "wrong_target"
            self._write(row)
            return

        gt, face = actor_reference(target, self.reference, np.asarray(sensor_to_world)[:2, 3])
        gc = actor_center(target)
        v = target.get_velocity()
        tf = target.get_transform()
        yaw = math.radians(tf.rotation.yaw)
        w = self._yaw_rate(target, obs["timestamp"], yaw)
        # Velocity of the reference point, not of the actor origin: in a turn the rear face also
        # swings sideways, v_ref = v + omega x r (r = origin -> reference point; 2-D, z up, yaw x->y).
        r = gt - np.array([tf.location.x, tf.location.y])
        v_ref = np.array([v.x, v.y]) + (0.0 if w is None else w) * np.array([-r[1], r[0]])
        gt_s = transform_points(np.linalg.inv(sensor_to_world), gt)
        rng = float(np.hypot(*gt_s))
        row.update(target_id=target.id, gt_ref=face, gt_x=gt[0], gt_y=gt[1], gt_cx=gc[0], gt_cy=gc[1],
                   gt_length=2 * target.bounding_box.extent.x, gt_vx=v.x, gt_vy=v.y,
                   gt_speed=math.hypot(v.x, v.y), gt_sx=gt_s[0], gt_sy=gt_s[1], gt_range=rng,
                   gt_bearing_deg=math.degrees(math.atan2(gt_s[1], gt_s[0])),
                   gt_yaw_deg=tf.rotation.yaw, gt_ref_vx=v_ref[0], gt_ref_vy=v_ref[1])
        if w is not None:
            row["gt_yaw_rate_dps"] = math.degrees(w)

        if estimate is not None:
            e = estimate.x - np.array([gt[0], gt[1], v_ref[0], v_ref[1]])
            # tiny jitter: the CTRV->[px,py,vx,vy] covariance is singular at zero speed
            P = estimate.P + 1e-9 * np.eye(4)
            row.update(kf_err_x=e[0], kf_err_y=e[1], kf_err_vx=e[2], kf_err_vy=e[3],
                       kf_nees=float(e @ np.linalg.solve(P, e)),
                       kf_nees_pos=float(e[:2] @ np.linalg.solve(P[:2, :2], e[:2])))
            if np.hypot(*v_ref) > 1.0:   # course is only defined when moving
                course = math.atan2(v_ref[1], v_ref[0])
                row["kf_err_heading_deg"] = math.degrees(wrap(estimate.heading - course))
            if estimate.yaw_rate is not None and w is not None:
                row["kf_err_yaw_rate_dps"] = math.degrees(estimate.yaw_rate - w)

        if meas.detected:
            err = meas.z - gt
            # radial/tangential split in the sensor frame (radial = along the line of sight)
            err_s = meas.z_sensor - gt_s
            ur = gt_s / max(rng, 1e-6)
            ut = np.array([-ur[1], ur[0]])
            raw_err = meas.detection.center_world - gt
            row.update(err_x=err[0], err_y=err[1], err_radial=float(err_s @ ur),
                       err_tangential=float(err_s @ ut), raw_err_x=raw_err[0], raw_err_y=raw_err[1])
            row["status"] = "ok" if np.linalg.norm(err) < self.match_radius else "wrong_target"
        else:
            row["status"] = self._miss_reason(meas, gt, gt_s)
        self._write(row)

    def _miss_reason(self, meas, gt, gt_s):
        deg = self.degradation
        if deg is not None and not deg.visible(gt_s):
            if deg.max_range is not None and np.hypot(*gt_s) > deg.max_range:
                return "out_of_range"
            return "out_of_fov"
        near = [d for d in meas.detections_raw if np.linalg.norm(d.center_world - gt) < self.match_radius]
        if not near:
            return "not_detected"
        if not any(d.measured is not None for d in near):
            return "outage" if getattr(deg, "in_burst", False) else "dropout"
        if not any(any(d is k for k in meas.detections) for d in near):
            return "filtered"
        return "missed_association"

    def _write(self, row):
        self._w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
        self.rows += 1
        if self.rows % 100 == 0:
            self._f.flush()

    def close(self):
        if not self._f.closed:
            self._f.close()
