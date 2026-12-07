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

from .localization import PoseNoise
from .evaluation import PerceptionLogger, SafetyLogger, actor_center, actor_reference
from .perception import LidarTargetPerception, LidarVehicleDetector, SensorDegradation, transform_points
from .control import ActivePerceptionController, Reacquisition
from .safety import SafetyLayer
from .tracking import make_tracker
from .weather import apply_friction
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


_TL_INDEX = {}


def traffic_light_index(world):
    """HD-map stop lines of every traffic light: {(road_id, lane_id): [(s, light), ...]}.
    Cached per world (lights are static actors; their state is read live)."""
    key = world.id
    if key not in _TL_INDEX:
        idx = {}
        for tl in world.get_actors().filter("traffic.traffic_light"):
            for wp in tl.get_stop_waypoints():
                idx.setdefault((wp.road_id, wp.lane_id), []).append((wp.s, tl))
        _TL_INDEX.clear()
        _TL_INDEX[key] = idx
    return _TL_INDEX[key]


@register_agent("waypoint_follower")
class WaypointFollowerAgent(Agent):
    """
    Baseline modular controller using ground-truth localization and the HD map:
      - route:     random walk along map waypoints
      - lateral:   pure pursuit
      - longitudinal: PID on speed
      - traffic lights (traffic_lights: lookahead): finds the next stop line on its route in the
        HD map and brakes smoothly (b_light) to stop 1 m before it on red, and on yellow when it
        can still stop with at most yellow_decel; past the line it clears the junction.
        traffic_lights: trigger is the old behaviour (stop only inside CARLA's trigger volume,
        too late to stop from speed, so cars rolled through red lights).
    Swap any piece out for your own perception / planning / control.
    """

    def __init__(self, target_speed_kmh=30.0, lookahead_gain=0.8, min_lookahead=5.0,
                 kp=0.6, ki=0.05, kd=0.02, waypoint_spacing=2.0, seed=None,
                 traffic_lights="lookahead", b_light=2.5, yellow_decel=3.5, **params):
        super().__init__(**params)
        if traffic_lights not in ("lookahead", "trigger"):
            raise ValueError("traffic_lights must be 'lookahead' or 'trigger'")
        self.traffic_lights, self.b_light, self.yellow_decel = traffic_lights, float(b_light), float(yellow_decel)
        self._b_light_dry, self._yellow_decel_dry = self.b_light, self.yellow_decel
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
        # weather: plan gentler braking on a slippery road (av/weather.py)
        self.decel_scale = getattr(getattr(env, "weather", None), "decel_scale", 1.0)
        self.b_light = self._b_light_dry * self.decel_scale
        self.yellow_decel = self._yellow_decel_dry * self.decel_scale
        self._init_lights(env.world)

    def _init_lights(self, world):
        self._tl_index = traffic_light_index(world)
        bb = self.vehicle.bounding_box
        self._front = bb.location.x + bb.extent.x
        self._light_stop = False
        self._prev_line = None
        self._yellow_choice = None        # (light id, stop?) decided at the start of a yellow
        self.red_light_violations = 0     # evaluation only: entered a junction on red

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
        """Is the car stopping (or stopped) for a traffic light this tick?"""
        if self.traffic_lights == "trigger":
            return (self.vehicle.is_at_traffic_light()
                    and self.vehicle.get_traffic_light_state() == carla.TrafficLightState.Red)
        return self._light_stop

    def _light_ahead(self, lookahead):
        """(distance from the car to the next stop line on its route, m, light) or None."""
        loc = self.vehicle.get_location()
        prev, d = loc, 0.0
        for wp in self.route:
            l = wp.transform.location
            d += l.distance(prev)
            prev = l
            if d > lookahead:
                return None
            for s, tl in self._tl_index.get((wp.road_id, wp.lane_id), ()):
                if abs(wp.s - s) < 0.5 * self.spacing + 0.1:
                    return d, tl
        return None

    def _light_limit(self, speed):
        """Speed limit (m/s) from the traffic light ahead; sets self._light_stop."""
        self._light_stop = False
        hit = self._light_ahead(max(40.0, speed ** 2 / (2 * self.b_light) + 15.0))
        if hit is None:
            self._yellow_choice = None
            return math.inf
        d, tl = hit
        gap = d - self._front - 1.0                  # front bumper 1 m before the stop line
        state = tl.get_state()
        stop = state == carla.TrafficLightState.Red
        if state == carla.TrafficLightState.Yellow:
            # decide once per yellow phase and keep to it: stop if that is still comfortable.
            # (Re-deciding every tick flipped a car that had started braking to "go" close to
            # the line, when the remaining deceleration crept above yellow_decel, and it then
            # crossed just after the light turned red.)
            if self._yellow_choice is None or self._yellow_choice[0] != tl.id:
                self._yellow_choice = (tl.id, gap > 0 and speed ** 2 / (2 * gap) < self.yellow_decel)
            stop = self._yellow_choice[1]
        else:
            self._yellow_choice = None
        if not stop:
            return math.inf
        self._light_stop = True
        return math.sqrt(2 * self.b_light * max(gap, 0.0))

    def _check_violation(self):
        """Evaluation only: did the front bumper cross a stop line on red this tick?"""
        hit = self._light_ahead(30.0)
        prev, self._prev_line = self._prev_line, hit
        if prev is None:
            return False
        d_prev, tl = prev
        d_now = hit[0] if (hit is not None and hit[1].id == tl.id) else -1.0   # line now behind
        crossed = d_prev - self._front > 0.0 >= d_now - self._front
        if crossed and d_prev < 15.0 and tl.get_state() == carla.TrafficLightState.Red:
            self.red_light_violations += 1
            return True
        return False

    def run_step(self, obs):
        t, speed = obs["ego"]["transform"], obs["ego"]["speed"]
        self._extend_route()
        self._prune_route(t)

        self.info = {}
        v_limit, emergency = self._speed_limit(obs)
        cruise = self._cruise_speed(obs)
        if self.traffic_lights == "lookahead":
            target_speed = min(cruise, self._light_limit(speed))
        else:
            target_speed = 0.0 if self._red_light() else cruise
        self.ran_red = self._check_violation()
        target_speed = min(target_speed, v_limit)
        if target_speed < 0.5:
            target_speed = 0.0
        steer = self._lateral(t, speed)
        throttle, brake = self._longitudinal(speed, target_speed)
        if target_speed == 0.0:
            throttle, brake = 0.0, max(brake, 0.5)
        if emergency:
            throttle, brake = 0.0, 1.0

        self.info.update({"target km/h": round(target_speed * 3.6), "route pts": len(self.route)})
        return carla.VehicleControl(throttle=throttle, steer=steer, brake=brake)

    def _speed_limit(self, obs):
        """(speed limit m/s, emergency brake) from a safety layer; none in the plain follower."""
        return math.inf, False

    def _cruise_speed(self, obs):
        """Desired speed before traffic-light and safety limits: the fixed cruise speed here,
        chosen by the active controller in LidarActiveAgent."""
        return self.target_speed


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


@register_agent("safe_waypoint")
class SafeWaypointAgent(WaypointFollowerAgent):
    """
    Waypoint follower with the safety layer (av/safety.py): keeps a safe following distance,
    stops for obstacles on its route, yields to vehicles whose predicted path crosses its own at
    the same time (e.g. oncoming traffic when turning left), and brakes in an emergency.
    Uses only the LiDAR, the ego's own pose and the HD map.

    params: lidar_sensor, safety: {enabled: true, <SafetyLayer arguments>}
    """

    def __init__(self, lidar_sensor="lidar", safety=None, **kwargs):
        super().__init__(**kwargs)
        self.lidar_sensor = lidar_sensor
        sp = dict(safety or {})
        self.safety_enabled = bool(sp.pop("enabled", True))
        self.prediction_branches = int(sp.pop("prediction_branches", 6))
        # any vehicle-sized-or-larger cluster matters for safety (buses, trucks), not just cars
        self.safety_detector_params = {"max_length": 16.0, "max_width": 3.6, "merge_max_length": 16.0,
                                       "reference": "center", **sp.pop("detector", {})}
        self.safety_params = sp

    def setup(self, env):
        super().setup(env)
        s_cfg = next((s for s in env.cfg.get("sensors", []) if s["name"] == self.lidar_sensor), None)
        if s_cfg is None or s_cfg.get("type") != "lidar":
            raise ValueError(f"{type(self).__name__} needs a lidar sensor named '{self.lidar_sensor}' in config.sensors")
        mount = s_cfg.get("transform") or {}
        self.mount_matrix = np.array(make_transform(mount).get_matrix())
        bb = self.vehicle.bounding_box
        self.safety = SafetyLayer(front_offset=bb.location.x + bb.extent.x,
                                  rear_offset=bb.extent.x - bb.location.x,
                                  half_width=bb.extent.y, **self.safety_params)
        # weather: everyone brakes less on a slippery road, so plan longer gaps
        for k in ("b_comfort", "b_object", "b_emergency_trigger"):
            setattr(self.safety, k, getattr(self.safety, k) * self.decel_scale)
        self._safety_detector = LidarVehicleDetector(mount_height=mount.get("z", 0.0),
                                                     **self.safety_detector_params)
        # weather degrades the safety layer's view of other vehicles too (misses, noise, outages)
        w_sensor = getattr(getattr(env, "weather", None), "sensor", None)
        self._safety_degradation = (SensorDegradation(weather=dict(w_sensor), seed=env.cfg.get("seed"))
                                    if w_sensor else None)
        self.safety_decision = None
        self._road_lanes = carla.LaneType.Driving | carla.LaneType.Parking | carla.LaneType.Shoulder | carla.LaneType.Bidirectional

    def _sensor_to_world(self, obs):
        return np.array(obs["ego"]["transform"].get_matrix()) @ self.mount_matrix

    def _speed_limit(self, obs):
        if not self.safety_enabled:
            return math.inf, False
        pts = obs["sensors"].get(self.lidar_sensor)
        M = self._sensor_to_world(obs)
        dets, sizes = [], []
        if pts is not None and len(pts):
            z = self.vehicle.get_location().z
            found = self._safety_detector.detect(pts)
            if self._safety_degradation is not None:
                found = self._safety_degradation.apply(found, obs["timestamp"])
            for d in found:
                c = d.vehicle_center if d.vehicle_center is not None else d.center
                if d.measured is not None:          # injected noise, if any
                    c = np.asarray(c, dtype=float).copy()
                    c[:2] = c[:2] + (d.measured[:2] - d.center[:2])
                c = transform_points(M, c)
                # vehicles are on the road (incl. parking / shoulder lanes); poles, trees and
                # walls are not, and their jittering clusters would look like slow movers
                loc = carla.Location(x=float(c[0]), y=float(c[1]), z=z)
                if self.map.get_waypoint(loc, project_to_road=False, lane_type=self._road_lanes) is None:
                    continue
                dets.append(c)
                sizes.append(d.extent)
        world = None
        if pts is not None and len(pts):
            world = pts[:, :3] @ M[:3, :3].T + M[:3, 3]
        route = list(self.route)[:40]
        path_xy = np.array([[w.transform.location.x, w.transform.location.y] for w in route])
        path_z = np.array([w.transform.location.z for w in route])
        e = obs["ego"]
        dec = self.safety.step(obs["timestamp"], (e["x"], e["y"]), e["speed"], path_xy, path_z=path_z,
                               points_world=world, detections_xy=np.array(dets).reshape(-1, 2),
                               detection_sizes=np.array(sizes).reshape(-1, 2), sensor_xy=M[:2, 3], predict_paths=self._predict_paths,
                               v_target=self.target_speed)
        self.safety_decision = dec
        limit = "-" if math.isinf(dec.v_allow) else f"{dec.v_allow * 3.6:.0f} km/h"
        self.info["safety"] = f"{dec.reason}  limit {limit}" + ("  (committed)" if dec.committed else "")
        if dec.emergency:
            self.info["AEB"] = "BRAKING"
        return dec.v_allow, dec.emergency

    def _predict_paths(self, position, velocity, length):
        """Map-based prediction: the lanes a vehicle at `position` moving with `velocity` can
        follow for `length` m (every branch at junctions). None: not on a lane it drives along,
        the safety layer then predicts a straight line."""
        loc = carla.Location(x=float(position[0]), y=float(position[1]),
                             z=self.vehicle.get_location().z)
        wp = self.map.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
        if wp is None or wp.transform.location.distance(loc) > 2.5:
            return None
        f = wp.transform.get_forward_vector()
        speed = math.hypot(velocity[0], velocity[1])
        if (f.x * velocity[0] + f.y * velocity[1]) < 0.5 * speed:
            return None
        step = 2.0
        paths = [[wp]]
        for _ in range(int(length / step)):
            grown = []
            for p in paths:
                nxt = p[-1].next(step)
                if not nxt:
                    grown.append(p)
                    continue
                for n in nxt[: max(1, self.prediction_branches - len(grown))]:
                    grown.append(p + [n])
            paths = grown[: self.prediction_branches]
        out = []
        for p in paths:
            xy = np.array([[w.transform.location.x, w.transform.location.y] for w in p])
            out.append(np.vstack([np.asarray(position, dtype=float)[None], xy]))
        return out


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
        self.m = self.est = None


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
        self._init_lights(env.world)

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
        if self.traffic_lights == "lookahead":
            target = min(target, self._light_limit(speed))
        elif self._red_light():
            target = 0.0
        if self._blocked(t) or target < 0.5:
            target = 0.0
        self.ran_red = self._check_violation()
        steer = self._lateral(t, speed)
        throttle, brake = self._longitudinal(speed, target)
        if target == 0.0:
            throttle, brake = 0.0, max(brake, 0.5)
        self.vehicle.apply_control(carla.VehicleControl(throttle=throttle, steer=steer, brake=brake))


@register_agent("lidar_tracking")
class LidarTrackingAgent(SafeWaypointAgent):
    """
    Methodology steps 1-2 (LiDAR perception + Kalman filter) in the loop, with the baseline
    (waypoint follower + safety layer, see SafeWaypointAgent) driving. This is the passive
    baseline for the experiments. The safety layer runs its own detector (any vehicle size) and
    logs its decisions to safety.csv (with evaluation-only ground-truth gaps and collisions).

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
    - pose_noise: optional {position_std: 0.3, heading_std_deg: 1.0, tau: 5.0} ego localization
      error (av/localization.py). The target pipelines and the active controller then use an
      estimated ego pose and the tracker's R includes the resulting error; map lookups, the
      safety layer and the evaluation keep the true pose.
    """

    def __init__(self, perception=None, tracker=None, lead_vehicle=None, on_road_only=True,
                 log_dir="runs", log=True, route_length=1500, shadow_trackers=None, pose_noise=None,
                 **kwargs):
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
        self.pose_params = dict(pose_noise) if pose_noise else None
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
        self.pose_noise = None
        if self.pose_params and self.pose_params.get("enabled", True):
            self.pose_noise = PoseNoise(seed=env.cfg.get("seed"), **self.pose_params)
            print(f"[lidar_tracking] ego pose noise: {self.pose_params}")
        self._M_est = None
        for i, tparams in enumerate([self.tracker_params] + self.shadow_params):
            tp = dict(tparams)
            label = tp.pop("name", None)
            perception_params = _deep_merge(self.perception_params, tp.pop("perception", None) or {})
            weather_sensor = getattr(getattr(env, "weather", None), "sensor", None)
            if weather_sensor:      # the environment degrades every pipeline's LiDAR the same way
                perception_params = _deep_merge(perception_params, {"degradation": {"weather": dict(weather_sensor)}})
            perception = LidarTargetPerception.from_params(
                perception_params, mount_height=mount.get("z", 0.0), seed=env.cfg.get("seed"))
            tp.pop("init_velocity", None)
            tp.setdefault("model", "ctrv")
            # the filter must know about injected noise (none at the default level) and about
            # the ego pose error (none unless pose_noise is set)
            if self.pose_noise is not None:
                deg, pose = perception.degradation, self.pose_noise
                tp.setdefault("extra_cov", lambda z, sxy, d=deg, p=pose: d.covariance(z, sxy) + p.covariance(z, sxy))
            else:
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
        if getattr(self, "safety_logger", None) is not None:
            self.safety_logger.close()
        self.safety_logger = None
        if self.log_enabled:
            self.safety_logger = SafetyLogger(os.path.join(self.log_dir, stamp, "safety.csv"),
                                              env.world, self.vehicle, env.sensors)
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
                max_gap=float(cfg.get("max_gap", 20.0)), wait_gap=float(cfg.get("wait_gap", 28.0)),
                traffic_lights=cfg.get("traffic_lights", self.traffic_lights),
                b_light=self.b_light, yellow_decel=self.yellow_decel)
            apply_friction(lead, getattr(getattr(self.env, "weather", None), "friction", 1.0))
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

    def _pipeline_track(self, pipe, pts, M, t, obs, verbose):
        """Association + filter for one pipeline. Returns (Measurement, TrackEstimate)."""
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
        pipe.m, pipe.est = m, est
        return m, est

    def _lead_ground_truth(self, pts, M):
        """Evaluation only: where the lead really is and whether the LiDAR can see it, so lost
        ticks can be attributed (out of range / outside the FOV / occluded / missed)."""
        out = {"lead_alive": 0}
        if self.lead is None or not self.lead.is_alive:
            return out
        tf = self.lead.get_transform()
        bb = self.lead.bounding_box
        bb_local = np.array([bb.location.x, bb.location.y, bb.location.z])
        c = tf.transform(carla.Location(*bb_local))     # transform() works in place: use a copy
        s = M[:2, 3]
        los = np.array([c.x - s[0], c.y - s[1]])
        rng = float(np.hypot(*los))
        yaw = math.atan2(M[1, 0], M[0, 0])
        bearing = math.atan2(los[1], los[0]) - yaw
        bearing = math.atan2(math.sin(bearing), math.cos(bearing))
        deg = self.perception.degradation
        out.update(lead_alive=1, lead_range=round(rng, 2), lead_bearing_deg=round(math.degrees(bearing), 1),
                   lead_in_fov=int(deg.in_fov(rng, bearing)) if hasattr(deg, "in_fov") else 1)
        # LiDAR points on the lead (inside its box, slightly enlarged)
        n_pts = 0
        if pts is not None and len(pts):
            w = pts[:, :3] @ M[:3, :3].T + M[:3, 3]
            inv = np.array(tf.get_inverse_matrix())
            loc = w @ inv[:3, :3].T + inv[:3, 3] - bb_local
            e = np.array([bb.extent.x, bb.extent.y, bb.extent.z]) + 0.2
            inside = np.all(np.abs(loc) <= e, axis=1) & (loc[:, 2] > 0.2 - bb.extent.z)   # not the road
            n_pts = int(np.sum(inside))
        out["lead_points"] = n_pts
        # another vehicle's box across the line of sight (sensor -> lead centre)
        occluder = 0
        u = los / max(rng, 1e-6)
        samples = s[None] + np.outer(np.arange(1.0, max(rng - 2.5, 1.0), 0.5), u)
        for a in self.env.world.get_actors().filter("vehicle.*"):
            if a.id in (self.lead.id, self.vehicle.id):
                continue
            al = a.get_location()
            d = np.array([al.x - s[0], al.y - s[1]])
            along = float(d @ u)
            if along < 0 or along > rng or abs(d[0] * u[1] - d[1] * u[0]) > 6.0:
                continue
            atf, abb = a.get_transform(), a.bounding_box
            ac = atf.transform(carla.Location(abb.location.x, abb.location.y, abb.location.z))
            ay = math.radians(atf.rotation.yaw)
            rel = samples - np.array([ac.x, ac.y])
            lx = rel[:, 0] * math.cos(ay) + rel[:, 1] * math.sin(ay)
            ly = -rel[:, 0] * math.sin(ay) + rel[:, 1] * math.cos(ay)
            if np.any((np.abs(lx) <= abb.extent.x) & (np.abs(ly) <= abb.extent.y)):
                occluder = a.id
                break
        out["lead_occluder"] = occluder
        return out

    def _pipeline_log(self, pipe, obs, M, extra):
        if pipe.logger is None:
            return
        is_lead = int(self.lead is not None and pipe.target_actor is not None
                      and pipe.target_actor.id == self.lead.id)
        pipe.logger.log(self.step_count, obs, pipe.m, pipe.target_actor, M, pipe.est,
                        extra={**extra, "target_is_lead": is_lead})

    def run_step(self, obs):
        if self.lead_driver is not None and self.lead.is_alive:
            self.lead_driver.drive(obs["timestamp"])
        pts = obs["sensors"].get(self.lidar_sensor)
        M = self._sensor_to_world(obs)
        t = obs["timestamp"]
        # the target pipeline places detections with the estimated ego pose (exact by default)
        M_est = self.pose_noise.perturb(M, t) if self.pose_noise is not None else M
        self._M_est = M_est
        # 1. perception + tracking (independent of this tick's control)
        for i, pipe in enumerate(self.pipelines):
            self._pipeline_track(pipe, pts, M_est, t, obs, verbose=(i == 0))
        main = self.pipelines[0]
        self.measurement, self.estimate, self.target_actor = main.m, main.est, main.target_actor
        # 2. control: waypoint following limited by the safety layer
        control = super().run_step(obs)
        # 3. logs
        dec = self.safety_decision
        extra = {"ego_aeb": int(bool(dec and dec.emergency)), "ego_red_light": int(self._red_light())}
        if self.log_enabled:
            extra.update(self._lead_ground_truth(pts, M))
        if self.pose_noise is not None:
            dx, dy, dpsi = self.pose_noise.err
            extra.update(pose_err_x=round(float(dx), 3), pose_err_y=round(float(dy), 3),
                         pose_err_yaw_deg=round(math.degrees(float(dpsi)), 3))
        for pipe in self.pipelines:
            self._pipeline_log(pipe, obs, M, extra)
        if self.safety_logger is not None:
            lead_ran = int(bool(self.lead_driver is not None and getattr(self.lead_driver, "ran_red", False)))
            self.safety_logger.log(self.step_count, obs, dec, self.target_speed, len(self.safety.objects.tracks),
                                   red_light=self._red_light(), tracks=self.safety.objects.tracks,
                                   extra={"ego_ran_red": int(self.ran_red), "lead_ran_red": lead_ran,
                                          **getattr(self, "ctrl_log", {})})
        self.step_count += 1
        info = dict(self.info)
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
        Minv = np.linalg.inv(M)
        for tr in self.safety.objects.tracks:                              # safety-layer tracks
            if tr.confirmed:
                q = Minv @ np.array([tr.position[0], tr.position[1], M[2, 3], 1.0])
                marks.append((q[0], q[1], (220, 0, 220), 3))
        for c in (dec.conflicts if dec is not None else []):               # predicted conflicts
            q = Minv @ np.array([c.point[0], c.point[1], M[2, 3], 1.0])
            marks.append((q[0], q[1], (255, 140, 0), 6))
        if self.target_actor is not None and self.target_actor.is_alive:   # display only
            ref, _ = actor_reference(self.target_actor, self.perception.detector.reference, M[:2, 3])
            g = np.linalg.inv(M) @ np.array([ref[0], ref[1], actor_center(self.target_actor)[2], 1.0])
            marks.append((g[0], g[1], (255, 60, 60), 3))
        self.bev_marks = marks
        return control

    def close(self):
        lead_v = self.lead_driver.red_light_violations if self.lead_driver is not None else 0
        print(f"[lidar_tracking] red-light violations (crossed a stop line on red): "
              f"ego {getattr(self, 'red_light_violations', 0)}, lead {lead_v}")
        if getattr(self, "safety_logger", None) is not None:
            self.safety_logger.close()
            print(f"[lidar_tracking] wrote {self.safety_logger.rows} rows to {self.safety_logger.path}")
            self.safety_logger = None
        for pipe in self.pipelines:
            if pipe.logger is not None:
                pipe.logger.close()
                print(f"[lidar_tracking] wrote {pipe.logger.rows} rows to {pipe.logger.path}")
                pipe.logger = None


@register_agent("lidar_active")
class LidarActiveAgent(LidarTrackingAgent):
    """
    Methodology step 3: the proposed agent. Identical to lidar_tracking (same perception,
    tracker, safety layer, traffic lights, lead vehicle and logs) except for the cruise speed,
    which av.control.ActivePerceptionController chooses each tick to keep the target's predicted
    tracking uncertainty low, trading it against progress and comfort. The traffic-light limit
    and the safety layer still cap the chosen speed, exactly as for the baseline.

    controller:  ActivePerceptionController params (horizon, dt, meas_per_step, accels, w_speed,
                 w_accel, command_lead, detect_r50, detect_width, detect_pmax) plus
                 max_speed_kmh   cap for the planned speed (default 1.25 x target_speed_kmh,
                                 never above the road's speed limit)
                 max_stale       s without a measurement after which the track is not trusted
                                 for planning (default 1.0)
                 reacquire       {enabled: true, timeout: 10, gap_ref: 15, gain: 0.5}: after the
                                 target is lost, chase its dead-reckoned position for up to
                                 `timeout` s (av.control.Reacquisition) before cruising
                 enabled         false = log the plan but drive the cruise speed (debugging)
    """

    def __init__(self, controller=None, **kwargs):
        super().__init__(**kwargs)
        c = dict(controller or {})
        self.ctrl_enabled = bool(c.pop("enabled", True))
        self.max_speed_kmh = c.pop("max_speed_kmh", None)
        self.max_stale = float(c.pop("max_stale", 1.0))
        r = dict(c.pop("reacquire", None) or {})
        self.reacquire_enabled = bool(r.pop("enabled", True))
        self.reacquisition = Reacquisition(**r)
        self.ctrl_params = c
        self.ctrl_log = {}
        self.plan = None

    def setup(self, env):
        super().setup(env)
        # range (sensor to the target's reference point, its rear face) -> bumper gap
        front_from_sensor = self.safety.front_offset - float(self.mount_matrix[0, 3])
        params = dict(self.ctrl_params)
        accels = np.asarray(params.pop("accels", np.linspace(-3.0, 2.0, 11)), dtype=float)
        accels = np.where(accels < 0, accels * self.decel_scale, accels)   # weather: gentler braking
        self.controller = ActivePerceptionController(
            gap_fn=lambda r, v_obj: self.safety._v_for_gap(r - front_from_sensor, v_obj),
            accels=accels, **params)
        self.reacquisition.reset()

    def _v_max(self):
        v = (self.max_speed_kmh / 3.6) if self.max_speed_kmh is not None else 1.25 * self.target_speed
        limit = self.vehicle.get_speed_limit()       # km/h, from the map
        if limit and limit > 0:
            v = min(v, limit / 3.6)
        return max(v, self.target_speed)

    def _cruise_speed(self, obs):
        est = self.estimate
        t = obs["timestamp"]
        self.plan, self.ctrl_log = None, {"ctrl_mode": "cruise", "ctrl_v_cmd": self.target_speed}
        # the track lives in the frame of the estimated ego pose: plan from there too
        M = self._M_est if getattr(self, "_M_est", None) is not None else self._sensor_to_world(obs)
        sensor_xy = M[:2, 3]
        if est is None or est.time_since_update > self.max_stale:
            # target lost: chase where it should be for a while, then cruise
            v = self.reacquisition.step(t, obs["ego"]["speed"], self._v_max()) if self.reacquire_enabled else None
            if v is None:
                return self.target_speed
            self.ctrl_log = {"ctrl_mode": "reacquire", "ctrl_v_cmd": v, "ctrl_range_end": self.reacquisition.gap}
            self.info["active"] = f"REACQUIRE {v * 3.6:.0f} km/h  gap ~{self.reacquisition.gap:.0f} m"
            return v if self.ctrl_enabled else self.target_speed
        rel = est.position - sensor_xy
        fwd = M[:2, 0]
        if float(rel @ fwd) < 0:                     # target behind the sensor: nothing to do
            return self.target_speed
        if est.time_since_update <= 0.5:
            self.reacquisition.observe(t, float(np.linalg.norm(rel)), float(np.linalg.norm(est.velocity)))
        route = list(self.route)[:60]
        if len(route) < 2:
            return self.target_speed
        path_xy = np.array([[w.transform.location.x, w.transform.location.y] for w in route])
        deg = self.perception.degradation
        t0 = time.perf_counter()
        plan = self.controller.plan(est, self.tracker.R_for, self.tracker.accel_std, sensor_xy,
                                    obs["ego"]["speed"], path_xy, v_ref=self.target_speed,
                                    v_max=self._v_max(), p_detect_extra=deg.detection_probability)
        self.plan = plan
        self.ctrl_log = {"ctrl_mode": "active" if self.ctrl_enabled else "shadow",
                         "ctrl_v_cmd": plan.v_cmd, "ctrl_accel": plan.accel,
                         "ctrl_pred_trace": plan.mean_trace, "ctrl_range_end": plan.range_end,
                         "ctrl_ms": round(1000 * (time.perf_counter() - t0), 2)}
        self.info["active"] = (f"{plan.v_cmd * 3.6:.0f} km/h  a {plan.accel:+.1f}  "
                               f"pred tr(P) {plan.mean_trace:.2f} m2  r_end {plan.range_end:.0f} m")
        return plan.v_cmd if self.ctrl_enabled else self.target_speed
