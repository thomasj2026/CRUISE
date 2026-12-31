import pytest

from av.perception import SensorDegradation
from av.weather import CONDITIONS, resolve


def test_conditions_degrade_monotonically():
    clear, rain, heavy = resolve("clear"), resolve("rain"), resolve("heavy_rain")
    assert clear.friction == 1.0 and clear.sensor == {}
    assert heavy.friction < rain.friction < clear.friction
    assert heavy.decel_scale < rain.decel_scale < 1.0
    p = [SensorDegradation(weather=c.sensor).detection_probability(20.0) for c in (clear, rain, heavy)]
    assert p[0] > p[1] > p[2]


def test_fog_shortens_range_most():
    fog = SensorDegradation(weather=resolve("fog").sensor)
    rain = SensorDegradation(weather=resolve("rain").sensor)
    assert fog.detection_probability(18.0) < rain.detection_probability(18.0)
    assert fog.detection_probability(5.0) > 0.85                 # still sees close vehicles


def test_overrides_and_errors():
    c = resolve({"condition": "fog", "friction": 0.8, "sensor": {"detect_range50": 12.0},
                 "carla": {"fog_density": 90}})
    assert c.name == "fog" and c.friction == 0.8 and c.sensor["detect_range50"] == 12.0
    assert c.sensor["dropout_prob"] == CONDITIONS["fog"]["sensor"]["dropout_prob"]
    assert c.carla["fog_density"] == 90 and c.carla["preset"] == "CloudyNoon"
    assert resolve(None).name == "clear"
    with pytest.raises(ValueError):
        resolve({"condition": "rain", "humidity": 3})
    # presets are not shared between resolutions
    resolve("rain").sensor["dropout_prob"] = 1.0
    assert resolve("rain").sensor["dropout_prob"] != 1.0
