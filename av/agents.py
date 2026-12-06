"""
Autonomy layer.
"""
import math
import os
import random
import time
from collections import deque

import numpy as np

import carla

from .evaluation import PerceptionLogger, actor_center, actor_reference
from .perception import LidarTargetPerception
from .tracking import make_tracker
from .sensors import make_transform

AGENT_REGISTRY = {}


def register_agent(name):
    def deco(cls):
        AGENT_REGISTRY[name] = cls
        return cls
    return deco


def make_agent(agent_cfg):
    agent_cfg = agent_cfg or {}
    name = agent_cfg.get("type", "idle")
    if name not in AGENT_REGISTRY:
        raise ValueError(f"Unknown agent '{name}'. Registered: {sorted(AGENT_REGISTRY)}")
    return AGENT_REGISTRY[name](**(agent_cfg.get("params") or {}))


class Agent:
    def __init__(self, **params):
        self.params = params
        self.info = {}          # anything here is shown on the display HUD

    def setup(self, env):
        """Called after every env.reset() with the fresh ego vehicle."""
        self.env = env
        self.vehicle = env.ego
        self.map = env.map

    def run_step(self, obs):
        raise NotImplementedError

    def close(self):
        """Called once when the run ends (flush logs etc.)."""


# ------------------------------------------------------------------
# Built-in agents
# ------------------------------------------------------------------
@register_agent("idle")
class IdleAgent(Agent):
    """Does nothing. Useful for checking sensors."""
    def run_step(self, obs):
        return carla.VehicleControl(throttle=0.0, brake=0.0)


@register_agent("autopilot")
class AutopilotAgent(Agent):
    """Hands the car to CARLA's Traffic Manager. Handy for collecting sensor data."""
    def setup(self, env):
        super().setup(env)
        self.vehicle.set_autopilot(True, env.tm_port)

    def run_step(self, obs):
        return None


@register_agent("waypoint_follower")
class WaypointFollowerAgent(Agent):
    """
    Baseline modular controller using ground-truth localization and the HD map:
      - route:     random walk along map waypoints
      - lateral:   pure pursuit
      - longitudinal: PID on speed
      - stops at red traffic lights
    Swap any piece out for your own perception / planning / control.
    """

    def __init__(self, target_speed_kmh=30.0, lookahead_gain=0.8, min_lookahead=5.0,
                 kp=0.6, ki=0.05, kd=0.02, waypoint_spacing=2.0, seed=None, **params):
        super().__init__(**params)
        self.target_speed = target_speed_kmh / 3.6
        self.k_ld, self.min_ld = lookahead_gain, min_lookahead
        self.kp, self.ki, self.kd = kp, ki, kd
        self.spacing = waypoint_spacing
        self.rng = random.Random(seed)

    def setup(self, env):
        super().setup(env)
        self.route = deque()
        self._integral = 0.0
        self._prev_err = 0.0
        self.dt = env.cfg.get("carla", {}).get("fixed_delta_seconds", 0.05) or 0.05
        self.wheelbase = 2.9
        wheels = self.vehicle.get_physics_control().wheels
        self.max_steer = math.radians(wheels[0].max_steer_angle) if wheels else math.radians(70.0)

    # --- planning ---------------------------------------------------
    def _extend_route(self, n=60):
        if not self.route:
            loc = self.vehicle.get_location()
            self.route.append(self.map.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving))
        while len(self.route) < n:
            options = self.route[-1].next(self.spacing)
            if not options:
                break
            self.route.append(self.rng.choice(options))

    def _prune_route(self, t):
        yaw = math.radians(t.rotation.yaw)
        while len(self.route) > 1:
            wp = self.route[0].transform.location
            dx, dy = wp.x - t.location.x, wp.y - t.location.y
            ahead = dx * math.cos(yaw) + dy * math.sin(yaw)
            if ahead < 1.0:   # behind or under the car
                self.route.popleft()
            else:
                break

    # --- control ----------------------------------------------------
    def _lateral(self, t, speed):
        ld = max(self.min_ld, self.k_ld * speed)
        target = self.route[-1].transform.location
        for wp in self.route:
            if wp.transform.location.distance(t.location) >= ld:
                target = wp.transform.location
                break
        yaw = math.radians(t.rotation.yaw)
        dx, dy = target.x - t.location.x, target.y - t.location.y
        local_x = math.cos(yaw) * dx + math.sin(yaw) * dy
        local_y = -math.sin(yaw) * dx + math.cos(yaw) * dy    # +y = right in CARLA
        alpha = math.atan2(local_y, local_x)
        steer_angle = math.atan2(2.0 * self.wheelbase * math.sin(alpha), ld)
        return float(np.clip(steer_angle / self.max_steer, -1.0, 1.0))

    def _longitudinal(self, speed, target_speed):
        err = target_speed - speed
        self._integral = float(np.clip(self._integral + err * self.dt, -10.0, 10.0))
        deriv = (err - self._prev_err) / self.dt
        self._prev_err = err
        u = self.kp * err + self.ki * self._integral + self.kd * deriv
        if u >= 0:
            return float(min(u, 0.75)), 0.0
        return 0.0, float(min(-u, 1.0))

    def _red_light(self):
        return (self.vehicle.is_at_traffic_light()
                and self.vehicle.get_traffic_light_state() == carla.TrafficLightState.Red)

    def run_step(self, obs):
        t, speed = obs["ego"]["transform"], obs["ego"]["speed"]
        self._extend_route()
        self._prune_route(t)

        target_speed = 0.0 if self._red_light() else self.target_speed
        steer = self._lateral(t, speed)
        throttle, brake = self._longitudinal(speed, target_speed)
        if target_speed == 0.0:
            throttle, brake = 0.0, max(brake, 0.5)

        self.info = {"target km/h": round(target_speed * 3.6), "route pts": len(self.route)}
        return carla.VehicleControl(throttle=throttle, steer=steer, brake=brake)


@register_agent("lidar_aeb")
class LidarAEBAgent(WaypointFollowerAgent):
    """
    Example of using a sensor in the loop: waypoint follower + automatic
    emergency braking when LiDAR sees points in a corridor ahead of the car.
    """

    def __init__(self, lidar_sensor="lidar", brake_distance=10.0, half_width=1.3,
                 z_min=-2.1, z_max=0.5, **kwargs):
        super().__init__(**kwargs)
        self.lidar_sensor = lidar_sensor
        self.brake_distance = brake_distance
        self.half_width = half_width
        self.z_min, self.z_max = z_min, z_max   # relative to the LiDAR mount; z_min filters out the road

    def run_step(self, obs):
        control = super().run_step(obs)
        pts = obs["sensors"].get(self.lidar_sensor)
        if pts is None or len(pts) == 0:
            return control
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        mask = (x > 2.5) & (x < self.brake_distance) & (np.abs(y) < self.half_width) \
            & (z > self.z_min) & (z < self.z_max)
        n = int(mask.sum())
        self.info["obstacle pts"] = n
        if n > 15:
            self.info["AEB"] = "BRAKING"
            return carla.VehicleControl(throttle=0.0, steer=control.steer, brake=1.0)
        self.info.pop("AEB", None)
        return control


def _deep_merge(base, override):
    """Copy of dict `base` with `override` merged in recursively."""
    out = dict(base)
    for k, v in override.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


class _Pipeline:
    """One perception association + tracker + logger chain of the lidar_tracking agent."""
    def __init__(self, perception, tracker, logger):
        self.perception, self.tracker, self.logger = perception, tracker, logger
        self.target_actor = None


class ScriptedLeadDriver(WaypointFollowerAgent):
    """Drives the lead (target) vehicle along a given route; part of the scenario, not the ego.

    Speed follows a slow sinusoid around speed_kmh (so the target accelerates and brakes), it stops
    at red lights, and it uses CARLA ground truth for two scenario rules: brake for a vehicle close
    ahead of it, and wait for the ego if the gap grows beyond max_gap (so the experiment does not
    lose its target for good). None of this is visible to the ego's perception or tracking.
    """

    def __init__(self, speed_kmh=30.0, speed_amplitude_kmh=6.0, speed_period=20.0,
                 max_gap=20.0, wait_gap=28.0, **kw):
        super().__init__(target_speed_kmh=speed_kmh, **kw)
        self.base_speed = speed_kmh / 3.6
        self.amplitude = speed_amplitude_kmh / 3.6
        self.period = float(speed_period)
        self.max_gap, self.wait_gap = float(max_gap), float(wait_gap)

    def attach(self, env, vehicle, route, ego):
        self.env, self.vehicle, self.map, self.ego = env, vehicle, env.map, ego
        self.route = deque(route)
        self._integral = 0.0
        self._prev_err = 0.0
        self.dt = env.cfg.get("carla", {}).get("fixed_delta_seconds", 0.05) or 0.05
        self.wheelbase = 2.9
        wheels = vehicle.get_physics_control().wheels
        self.max_steer = math.radians(wheels[0].max_steer_angle) if wheels else math.radians(70.0)

    def _blocked(self, t):
        """Another vehicle less than 8 m ahead within 1.5 m of the lead's path."""
        yaw = math.radians(t.rotation.yaw)
        f = np.array([math.cos(yaw), math.sin(yaw)])
        for a in self.env.world.get_actors().filter("vehicle.*"):
            if a.id == self.vehicle.id:
                continue
            l = a.get_location()
            d = np.array([l.x - t.location.x, l.y - t.location.y])
            ahead, side = float(d @ f), abs(float(d[0] * f[1] - d[1] * f[0]))
            if 0.0 < ahead < 8.0 and side < 1.5:
                return True
        return False

    def drive(self, timestamp):
        t = self.vehicle.get_transform()
        v = self.vehicle.get_velocity()
        speed = math.hypot(v.x, v.y)
        self._extend_route()
        self._prune_route(t)
        gap = t.location.distance(self.ego.get_location())
        target = self.base_speed + self.amplitude * math.sin(2 * math.pi * timestamp / self.period)
        if gap > self.wait_gap:
            target = 0.0
        elif gap > self.max_gap:
            target *= 0.5
        if self._red_light() or self._blocked(t):
            target = 0.0
        steer = self._lateral(t, speed)
        throttle, brake = self._longitudinal(speed, target)
        if target == 0.0:
            throttle, brake = 0.0, max(brake, 0.5)
        self.vehicle.apply_control(carla.VehicleControl(throttle=throttle, steer=steer, brake=brake))


@register_agent("lidar_tracking")
class LidarTrackingAgent(LidarAEBAgent):
    """
    Methodology steps 1-2 (LiDAR perception + Kalman filter) in the loop, with the baseline
    (waypoint follower + LiDAR AEB) driving. This is the passive baseline for the experiments.

    - Optionally spawns a lead vehicle ahead of the ego on the ego's own planned route and drives
      it along that route (ScriptedLeadDriver: varying speed, red lights, waits for the ego),
      so there is something to track through junctions and turns.
    - Each tick: LiDAR sweep -> av.perception.LidarTargetPerception -> target measurement z: world
      (x, y) of the target's reference point (default: centre of its rear face).
    - av.tracking estimates the target's position, velocity and covariance (CTRV EKF by default,
      tracker.model: cv for the constant-velocity KF); its prediction also gates association.
    - Logs measurement and estimate vs. CARLA ground truth to <log_dir>/<timestamp>/perception.csv
      (evaluation only: ground truth never reaches perception, tracking or control).
    - self.measurement / self.estimate hold the latest Measurement / TrackEstimate for a controller.
    - Set display.sensor to the LiDAR to see detections (yellow), the measurement (green), the
      estimate with its 2-sigma position uncertainty (cyan) and the true target (red).
    - shadow_trackers: optional list of further tracker configs (e.g. [{model: cv}]). Each runs
      its own degradation + association + filter on the same LiDAR sweeps and logs to
      perception_<name or model>.csv, so configurations are compared in one identical scenario.
      An entry may also carry `perception` (merged over the main perception params, e.g.
      {degradation: {level: high}}) and `name`. Only the main pipeline drives the HUD and
      self.estimate.
    """

    def __init__(self, perception=None, tracker=None, lead_vehicle=None, on_road_only=True,
                 log_dir="runs", log=True, route_length=1500, shadow_trackers=None, **kwargs):
        super().__init__(**kwargs)
        self.perception_params = perception or {}
        self.tracker_params = dict(tracker or {})
        self.init_velocity = self.tracker_params.pop("init_velocity", "ego")   # ego | zero
        self.lead_cfg = {"enabled": True, "distance": 15.0, "speed_kmh": None,
                         "blueprint": "vehicle.audi.a2", **(lead_vehicle or {})}
        self.lead_driver = None
        self.on_road_only = on_road_only
        self.log_dir, self.log_enabled = log_dir, log
        self.route_length = int(route_length)
        self.shadow_params = [dict(p) for p in (shadow_trackers or [])]
        self.pipelines = []

    def setup(self, env):
        super().setup(env)
        s_cfg = next((s for s in env.cfg.get("sensors", []) if s["name"] == self.lidar_sensor), None)
        if s_cfg is None or s_cfg.get("type") != "lidar":
            raise ValueError(f"lidar_tracking needs a lidar sensor named '{self.lidar_sensor}' in config.sensors")
        mount = s_cfg.get("transform") or {}
        self.mount_matrix = np.array(make_transform(mount).get_matrix())
        for pipe in self.pipelines:
            if pipe.logger is not None:
                pipe.logger.close()
        self.pipelines = []
        stamp = time.strftime("%Y%m%d-%H%M%S")
        names = set()
        for i, tparams in enumerate([self.tracker_params] + self.shadow_params):
            tp = dict(tparams)
            label = tp.pop("name", None)
            perception_params = _deep_merge(self.perception_params, tp.pop("perception", None) or {})
            perception = LidarTargetPerception.from_params(
                perception_params, mount_height=mount.get("z", 0.0), seed=env.cfg.get("seed"))
            tp.pop("init_velocity", None)
            tp.setdefault("model", "ctrv")
            # the filter must know about injected noise (none at the default level)
            tp.setdefault("extra_cov", perception.degradation.covariance)
            tracker = make_tracker(tp)
            name = "perception.csv" if i == 0 else f"perception_{label or tracker.model}.csv"
            if name in names:
                name = name.replace(".csv", f"_{i}.csv")
            names.add(name)
            logger = None
            if self.log_enabled:
                path = os.path.join(self.log_dir, stamp, name)
                logger = PerceptionLogger(path, perception.degradation, reference=perception.detector.reference)
                print(f"[lidar_tracking] {'main' if i == 0 else 'shadow'} tracker {tracker.model}: logging to {path}")
            self.pipelines.append(_Pipeline(perception, tracker, logger))
        main = self.pipelines[0]
        self.perception, self.tracker = main.perception, main.tracker
        self.measurement = None
        self.estimate = None
        self.target_actor = None
        self.step_count = 0
        self.bev_marks = []

        # Plan a long route now so a lead vehicle can be sent along the same road.
        self._extend_route(n=self.route_length)
        self.lead_driver = None
        self.lead = self._spawn_lead() if self.lead_cfg.get("enabled") else None

    def _spawn_lead(self):
        cfg = self.lead_cfg
        world = self.env.world
        bp_lib = world.get_blueprint_library()
        try:
            bp = bp_lib.find(cfg["blueprint"])
        except (IndexError, RuntimeError):
            bp = self.rng.choice([b for b in bp_lib.filter("vehicle.*")
                                  if int(b.get_attribute("number_of_wheels")) == 4])
        k0 = max(1, int(round(float(cfg["distance"]) / self.spacing)))
        route = list(self.route)
        for k in range(k0, min(k0 + 10, len(route) - 1)):
            tf = route[k].transform
            tf = carla.Transform(carla.Location(tf.location.x, tf.location.y, tf.location.z + 0.5), tf.rotation)
            lead = world.try_spawn_actor(bp, tf)
            if lead is None:
                continue
            # Scripted along the ego's own route. (The Traffic Manager's set_path was tried first
            # and ignored: in Town03's roundabout the lead took a different exit than the ego.)
            self.lead_driver = ScriptedLeadDriver(
                speed_kmh=float(cfg.get("speed_kmh") or self.target_speed * 3.6),
                speed_amplitude_kmh=float(cfg.get("speed_amplitude_kmh", 6.0)),
                speed_period=float(cfg.get("speed_period", 20.0)),
                max_gap=float(cfg.get("max_gap", 20.0)), wait_gap=float(cfg.get("wait_gap", 28.0)))
            self.lead_driver.attach(self.env, lead, route[k:], self.vehicle)
            self.env.npc_ids.append(lead.id)   # destroyed by the env with the other NPCs
            print(f"[lidar_tracking] lead vehicle {lead.type_id} (id {lead.id}) spawned "
                  f"{k * self.spacing:.0f} m ahead on the ego route")
            return lead
        print("[lidar_tracking] could not spawn a lead vehicle; tracking whatever is ahead")
        return None

    def _on_road(self, det):
        loc = carla.Location(x=float(det.world[0]), y=float(det.world[1]), z=self.vehicle.get_location().z)
        return self.map.get_waypoint(loc, project_to_road=False, lane_type=carla.LaneType.Driving) is not None

    def _lane_heading(self, xy):
        """Driving direction of the lane at a world point (HD map), rad, or None off-road."""
        loc = carla.Location(x=float(xy[0]), y=float(xy[1]), z=self.vehicle.get_location().z)
        wp = self.map.get_waypoint(loc, project_to_road=False, lane_type=carla.LaneType.Driving)
        return None if wp is None else math.radians(wp.transform.rotation.yaw)

    def _nearest_vehicle(self, xy, sensor_xy):
        """Evaluation only: which actor did perception lock on to?"""
        best, best_d = None, 3.0
        for a in self.env.world.get_actors().filter("vehicle.*"):
            if a.id == self.vehicle.id:
                continue
            c, _ = actor_reference(a, self.perception.detector.reference, sensor_xy)
            d = math.hypot(c[0] - xy[0], c[1] - xy[1])
            if d < best_d:
                best, best_d = a, d
        return best

    def _pipeline_step(self, pipe, pts, M, t, obs, extra, verbose):
        """Association + filter + logging for one pipeline. Returns (Measurement, TrackEstimate)."""
        pred, pred_cov = pipe.tracker.predicted_position_cov(t)
        m = pipe.perception.step(pts, M, t, predicted_world=pred, predicted_cov=pred_cov,
                                 detection_filter=self._on_road if self.on_road_only else None)
        # Kalman filter: restart on a new target, drop the track when perception gives up.
        if m.new_target or not m.acquired:
            pipe.tracker.reset()
        v0 = np.array(obs["ego"]["velocity"][:2]) if self.init_velocity == "ego" else None
        h0 = self._lane_heading(m.z) if (m.z is not None and not pipe.tracker.initialized) else None
        est = pipe.tracker.step(t, m.z, sensor_xy=M[:2, 3], velocity_prior=v0, heading_prior=h0)

        if m.new_target:   # evaluation only: which actor is this?
            pipe.target_actor = self._nearest_vehicle(m.z, M[:2, 3])
            who = "none" if pipe.target_actor is None else f"{pipe.target_actor.type_id} (id {pipe.target_actor.id})"
            print(f"[lidar_tracking] {pipe.tracker.model}{'' if verbose else ' (shadow)'}: "
                  f"t={m.t:.1f}s acquired target -> ground truth {who}")
        elif not m.acquired:
            pipe.target_actor = None
        if pipe.logger is not None:
            is_lead = int(self.lead is not None and pipe.target_actor is not None
                          and pipe.target_actor.id == self.lead.id)
            pipe.logger.log(self.step_count, obs, m, pipe.target_actor, M, est,
                            extra={**extra, "target_is_lead": is_lead})
        return m, est

    def run_step(self, obs):
        control = super().run_step(obs)
        if self.lead_driver is not None and self.lead.is_alive:
            self.lead_driver.drive(obs["timestamp"])
        info = dict(self.info)
        pts = obs["sensors"].get(self.lidar_sensor)
        M = np.array(obs["ego"]["transform"].get_matrix()) @ self.mount_matrix
        t = obs["timestamp"]
        extra = {"ego_aeb": int("AEB" in info), "ego_red_light": int(self._red_light())}
        for i, pipe in enumerate(self.pipelines):
            m, est = self._pipeline_step(pipe, pts, M, t, obs, extra, verbose=(i == 0))
            if i == 0:
                self.measurement, self.estimate, self.target_actor = m, est, pipe.target_actor
        self.step_count += 1
        m, est = self.measurement, self.estimate

        info["detections"] = len(m.detections)
        if m.detected:
            d = m.detection
            info["target"] = f"{d.range:5.1f} m  {math.degrees(d.bearing):+5.1f} deg  {d.num_points} pts"
        else:
            info["target"] = "searching" if not m.acquired else "MISSED"
        if est is not None:
            ego_v = np.array(obs["ego"]["velocity"][:2])
            gap = float(np.linalg.norm(est.position - M[:2, 3]))
            info["track"] = (f"range {gap:5.1f} m  v {np.linalg.norm(est.velocity) * 3.6:5.1f} km/h  "
                             f"rel {(np.linalg.norm(est.velocity) - np.linalg.norm(ego_v)) * 3.6:+5.1f}")
            info["sigma pos"] = f"{math.sqrt(est.trace_position):.2f} m  ({est.time_since_update:.1f} s since update)"
            if est.yaw_rate is not None:
                info["turn rate"] = f"{math.degrees(est.yaw_rate):+5.1f} deg/s"
        self.info = info

        marks = [(d.measured[0], d.measured[1], (255, 220, 0), 4) for d in m.detections]
        if m.detected:
            marks.append((m.z_sensor[0], m.z_sensor[1], (0, 255, 0), 7))
        if est is not None:
            e = np.linalg.inv(M) @ np.array([est.x[0], est.x[1], M[2, 3], 1.0])
            marks.append((e[0], e[1], (0, 220, 255), 3, 2.0 * math.sqrt(est.trace_position)))
        if self.target_actor is not None and self.target_actor.is_alive:   # display only
            ref, _ = actor_reference(self.target_actor, self.perception.detector.reference, M[:2, 3])
            g = np.linalg.inv(M) @ np.array([ref[0], ref[1], actor_center(self.target_actor)[2], 1.0])
            marks.append((g[0], g[1], (255, 60, 60), 3))
        self.bev_marks = marks
        return control

    def close(self):
        for pipe in self.pipelines:
            if pipe.logger is not None:
                pipe.logger.close()
                print(f"[lidar_tracking] wrote {pipe.logger.rows} rows to {pipe.logger.path}")
                pipe.logger = None
