"""
Weather conditions: one environmental setting that affects both the robot and its sensor.

CARLA's weather is visual only: rain and fog change the camera image, not the LiDAR returns or
the tyre grip. A condition here therefore sets three things together:

  carla    the visual weather (a carla.WeatherParameters preset plus overrides), so camera views
           and recordings match the condition
  sensor   LiDAR effects, stacked on top of any noise level by SensorDegradation(weather=...):
             - attenuation and backscatter (rain drops, fog droplets) shorten the range at which
               a vehicle still returns enough points: a range falloff (detect_range50/width)
             - scattered or lost returns: dropout_prob and extra position noise
             - spray from other vehicles / dense patches: bursty outages (burst_rate/duration)
  robot    tyre friction (scales every wheel's tire_friction, for the ego, the lead and the NPC
           traffic, so the physics really brakes and corners worse) and decel_scale, which
           scales the braking the ego plans with (safety layer, traffic lights, controller):
           on a wet road it keeps longer gaps and starts braking earlier.

Values are representative, not calibrated: wet asphalt grip is roughly 0.6-0.8 of dry, heavy
rain and fog cut automotive LiDAR detection ranges by tens of percent to more than half
(e.g. Heinzler et al., 2019; Kutila et al., 2018). They are the controlled variable of the
experiment; any of them can be overridden in the config.

Config (top-level `weather`):
  weather: ClearNoon                       # a CARLA preset only: visual, no sensor/robot effects
  weather: rain                            # a condition: clear | rain | heavy_rain | fog
  weather: {condition: fog, friction: 0.8, sensor: {detect_range50: 12}, carla: {fog_density: 80}}
"""
from dataclasses import dataclass, field

try:                      # optional, so the condition logic can be tested without CARLA
    import carla
except ImportError:       # pragma: no cover
    carla = None

CONDITIONS = {
    "clear": dict(carla={"preset": "ClearNoon"}, friction=1.0, decel_scale=1.0, sensor={}),
    "rain": dict(
        carla={"preset": "MidRainyNoon", "wetness": 80.0},
        friction=0.75, decel_scale=0.8,
        sensor=dict(detect_range50=24.0, detect_width=3.0, dropout_prob=0.08, radial_std=0.05,
                    bearing_std=0.004, burst_rate=0.05, burst_duration=0.5)),
    "heavy_rain": dict(
        carla={"preset": "HardRainNoon", "wetness": 100.0},
        friction=0.6, decel_scale=0.65,
        sensor=dict(detect_range50=18.0, detect_width=3.0, dropout_prob=0.15, radial_std=0.1,
                    bearing_std=0.008, burst_rate=0.15, burst_duration=1.0)),
    "fog": dict(
        carla={"preset": "CloudyNoon", "fog_density": 60.0, "fog_distance": 5.0, "fog_falloff": 1.0},
        friction=0.9, decel_scale=0.9,
        sensor=dict(detect_range50=15.0, detect_width=3.0, dropout_prob=0.1, radial_std=0.04,
                    bearing_std=0.003)),
}


@dataclass
class WeatherCondition:
    name: str = "clear"
    carla: dict = field(default_factory=lambda: {"preset": "ClearNoon"})
    friction: float = 1.0          # tyre friction relative to dry
    decel_scale: float = 1.0       # planned braking relative to dry
    sensor: dict = field(default_factory=dict)

    def carla_parameters(self):
        c = dict(self.carla)
        preset = getattr(carla.WeatherParameters, c.pop("preset", "ClearNoon"))
        w = carla.WeatherParameters()
        for k in dir(preset):
            v = getattr(preset, k)
            if not k.startswith("_") and isinstance(v, (int, float)) and not isinstance(v, bool):
                setattr(w, k, v)
        for k, v in c.items():
            if not hasattr(w, k):
                raise ValueError(f"unknown CARLA weather parameter '{k}'")
            setattr(w, k, float(v))
        return w


def resolve(spec):
    """Config value (None, a CARLA preset name, a condition name or a dict) -> WeatherCondition."""
    if spec is None:
        return WeatherCondition()
    if isinstance(spec, str):
        if spec in CONDITIONS:
            return WeatherCondition(name=spec, **{k: (dict(v) if isinstance(v, dict) else v)
                                                  for k, v in CONDITIONS[spec].items()})
        if carla is not None and not hasattr(carla.WeatherParameters, spec):
            raise ValueError(f"unknown weather '{spec}': use a condition {sorted(CONDITIONS)} "
                             "or a carla.WeatherParameters preset")
        return WeatherCondition(name="clear", carla={"preset": spec})    # visual only
    spec = dict(spec)
    cond = resolve(spec.pop("condition", "clear"))
    if "carla" in spec:
        c = spec.pop("carla")
        cond.carla = {**cond.carla, **({"preset": c} if isinstance(c, str) else c)}
    if "sensor" in spec:
        cond.sensor = {**cond.sensor, **(spec.pop("sensor") or {})}
    for k in ("friction", "decel_scale"):
        if k in spec:
            setattr(cond, k, float(spec.pop(k)))
    if spec:
        raise ValueError(f"unknown weather keys {sorted(spec)}")
    return cond


def apply_friction(vehicle, factor):
    """Scale the tyre friction of every wheel of a vehicle (CARLA physics)."""
    if vehicle is None or abs(factor - 1.0) < 1e-6:
        return
    pc = vehicle.get_physics_control()
    wheels = pc.wheels
    for w in wheels:
        w.tire_friction = w.tire_friction * factor
    pc.wheels = wheels
    vehicle.apply_physics_control(pc)
