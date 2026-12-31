import math

import numpy as np
import pytest

from av.safety import ObjectTracker, SafetyLayer, project_to_path, travel_time

DT = 0.05


def straight(n=40, spacing=2.0, start=(0.0, 0.0)):
    return np.array([[start[0] + spacing * (i + 1), start[1]] for i in range(n)])


def box_points(cx, cy, length=4.6, width=1.9, z0=0.3, z1=1.5, yaw=0.0, n=8):
    """LiDAR-like points on a box (world frame)."""
    xs = np.linspace(-length / 2, length / 2, n)
    ys = np.linspace(-width / 2, width / 2, n)
    zs = np.linspace(z0, z1, 3)
    g = np.array([(x, y, z) for x in xs for y in ys for z in zs])
    c, s = math.cos(yaw), math.sin(yaw)
    out = g.copy()
    out[:, 0] = cx + c * g[:, 0] - s * g[:, 1]
    out[:, 1] = cy + s * g[:, 0] + c * g[:, 1]
    return out


def test_projection_on_a_polyline():
    path = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
    s, lat, k, _ = project_to_path([[5.0, 1.0], [11.0, 5.0], [-2.0, 0.5]], path)
    assert np.allclose(s, [5.0, 15.0, -2.0]) and np.allclose(lat, [1.0, 1.0, 0.5])


def test_travel_time():
    assert travel_time(10.0, 10.0, 10.0) == pytest.approx(1.0)
    assert travel_time(4.0, 0.0, 10.0, accel=2.0) == pytest.approx(2.0)   # s = a t^2 / 2


def test_static_obstacle_on_path_limits_speed_then_emergency():
    sl = SafetyLayer()
    # 8 m/s needs 3 + 4 + 10.7 = 17.7 m to stop with margin: 25 m is fine, 15 m is not
    d = sl.step(0.0, (0, 0), 8.0, straight(), path_z=np.zeros(40), points_world=box_points(29.7, 0.0))
    assert d.reason == "obstacle" and d.obstacle_gap == pytest.approx(25.0, abs=0.2) and d.v_allow > 8.0
    d = SafetyLayer().step(0.0, (0, 0), 8.0, straight(), path_z=np.zeros(40), points_world=box_points(19.7, 0.0))
    assert d.obstacle_gap == pytest.approx(15.0, abs=0.2)
    assert 0 < d.v_allow < 8.0 and not d.emergency
    # 8 m/s with 4 m to the obstacle: emergency
    d = SafetyLayer().step(0.0, (0, 0), 8.0, straight(), path_z=np.zeros(40),
                           points_world=box_points(2.4 + 2.3 + 4.0, 0.0))
    assert d.emergency and d.v_allow == 0.0


def test_obstacle_beside_the_path_or_on_the_ground_is_ignored():
    sl = SafetyLayer()
    beside = box_points(20.0, 3.5)                                  # car in the next lane
    flat = np.column_stack([np.linspace(5, 60, 200), np.zeros(200), np.full(200, 0.1)])  # road
    d = sl.step(0.0, (0, 0), 8.0, straight(), path_z=np.zeros(40), points_world=np.vstack([beside, flat]))
    assert d.reason == "clear" and math.isinf(d.v_allow)


def test_uphill_road_is_not_an_obstacle():
    path = straight()
    z = 0.08 * path[:, 0]                                            # 8% grade
    road = np.column_stack([path[:, 0], np.zeros(40), z + 0.05])
    d = SafetyLayer().step(0.0, (0, 0), 8.0, path, path_z=z, points_world=road)
    assert d.reason == "clear"
    # without the road profile the same points would look like an obstacle
    d = SafetyLayer().step(0.0, (0, 0), 8.0, path, path_z=np.zeros(40), points_world=road)
    assert d.reason in ("obstacle", "emergency")


def test_curved_path_sees_obstacle_in_the_curve_not_straight_ahead():
    R = 25.0
    th = np.linspace(0.05, math.pi / 2, 40)
    path = np.column_stack([R * np.sin(th), R * (1 - np.cos(th))])  # left curve starting along +x
    in_curve = box_points(R * math.sin(0.9), R * (1 - math.cos(0.9)), yaw=0.9)
    straight_ahead = box_points(28.0, 0.0)                           # off the curve
    d = SafetyLayer().step(0.0, (0, 0), 8.0, path, path_z=np.zeros(40), points_world=straight_ahead)
    assert d.reason == "clear"
    d = SafetyLayer().step(0.0, (0, 0), 8.0, path, path_z=np.zeros(40), points_world=in_curve)
    assert d.reason == "obstacle" and d.obstacle_gap == pytest.approx(R * 0.9 - 2.3 - 2.4, abs=1.0)


def run_scene(sl, ego_speed, objects, path, steps=30, v_target=None):
    """objects: list of (x0, y0, vx, vy). Feeds detections (rear-face proxy = centre) and
    points for `steps` ticks; the ego is held at the origin with speed ego_speed."""
    d = None
    for k in range(steps):
        t = k * DT
        xy = np.array([[x + vx * t, y + vy * t] for x, y, vx, vy in objects]).reshape(-1, 2)
        pts = np.vstack([box_points(px, py, yaw=math.atan2(vy, vx) if (vx or vy) else 0.0)
                         for (px, py), (_, _, vx, vy) in zip(xy, objects)]) if len(objects) else None
        d = sl.step(t, (0, 0), ego_speed, path, path_z=np.zeros(len(path)), points_world=pts,
                    detections_xy=xy, v_target=v_target)
    return d


def test_following_a_lead_at_the_same_speed_is_allowed():
    """Lead 18 m ahead at 8 m/s, ego 8 m/s: the tracked speed makes this a safe gap."""
    d = run_scene(SafetyLayer(), 8.0, [(20.0, 0.0, 8.0, 0.0)], straight(), steps=40)
    assert d.reason == "follow" and d.obstacle_speed == pytest.approx(8.0, abs=0.7)
    assert d.v_allow > 8.0 and not d.emergency
    # the same gap to a stopped car is not safe at 8 m/s
    d = run_scene(SafetyLayer(), 8.0, [(20.0, 0.0, 0.0, 0.0)], straight(), steps=40)
    assert d.reason == "obstacle" and d.v_allow < 8.0


def test_yield_to_crossing_vehicle_that_arrives_together():
    """Junction 20 m ahead; a car from the right reaches it at the same time as the ego."""
    sl = SafetyLayer()
    d = run_scene(sl, 8.0, [(20.0, -25.0, 0.0, 10.0)], straight(), steps=20, v_target=8.0)
    assert d.reason == "yield"
    c = d.conflicts[0]
    stop_gap = c.s_ego - sl.conflict_radius - sl.front_offset - 1.0     # stop before the conflict
    assert d.v_allow == pytest.approx(math.sqrt(2 * sl.b_comfort * stop_gap))
    assert c.s_ego == pytest.approx(20.0, abs=2.5)


def test_no_yield_when_crossing_vehicle_passes_well_before_or_after():
    # far away: arrives ~5 s after the ego has cleared the junction
    d = run_scene(SafetyLayer(), 8.0, [(20.0, -80.0, 0.0, 10.0)], straight(), steps=20, v_target=8.0)
    assert d.reason == "clear"
    # moving away from our path
    d = run_scene(SafetyLayer(), 8.0, [(20.0, -10.0, 0.0, -10.0)], straight(), steps=20, v_target=8.0)
    assert d.reason == "clear"


def test_no_yield_to_oncoming_traffic_in_its_own_lane():
    d = run_scene(SafetyLayer(), 8.0, [(60.0, -3.5, -10.0, 0.0)], straight(), steps=20, v_target=8.0)
    assert d.reason == "clear"


def test_yield_to_oncoming_traffic_when_turning_across_it():
    """Ego turns left across the oncoming lane at a junction 15 m ahead."""
    path = [[2.0 * i, 0.0] for i in range(1, 9)]                     # straight to x = 16
    path += [[16.0 + 4.0 * math.sin(a), -4.0 * (1 - math.cos(a))] for a in np.linspace(0.2, math.pi / 2, 6)]
    path += [[20.0, -4.0 - 2.0 * i] for i in range(1, 15)]           # then along -y (left in CARLA)
    path = np.array(path)
    oncoming = (55.0, -3.5, -9.0, 0.0)                               # in the oncoming lane
    # seen from 55 m, where the measurement noise is large: needs ~2 s for a usable velocity
    d = run_scene(SafetyLayer(), 6.0, [oncoming], path, steps=40, v_target=6.0)
    assert d.reason == "yield"


def test_committed_when_too_close_to_stop():
    """Crossing conflict right in front: stopping is no longer possible, so do not try."""
    d = run_scene(SafetyLayer(), 12.0, [(7.0, -17.0, 0.0, 10.0)], straight(), steps=15, v_target=12.0)
    assert d.committed and d.reason != "yield"


def test_object_tracker_separates_crossing_vehicles_and_estimates_velocity():
    ot = ObjectTracker()
    for k in range(40):
        t = k * DT
        ot.step(t, [[10.0 + 8.0 * t, 0.0], [20.0, -10.0 + 6.0 * t]], sensor_xy=(0, 0))
    assert len(ot.tracks) == 2 and all(tr.confirmed for tr in ot.tracks)
    v = sorted([tuple(np.round(tr.velocity)) for tr in ot.tracks])
    assert np.allclose(v, [(0.0, 6.0), (8.0, 0.0)], atol=1.0)
    for k in range(40, 70):                                          # both disappear
        ot.step(k * DT, [], sensor_xy=(0, 0))
    assert ot.tracks == []


def test_new_tracks_do_not_trigger_yields():
    """A vehicle seen for only a few ticks has an unreliable velocity: no yield yet."""
    d = run_scene(SafetyLayer(), 8.0, [(20.0, -25.0, 0.0, 10.0)], straight(), steps=6, v_target=8.0)
    assert d.reason == "clear"


def test_slow_bus_pulling_out_beside_the_ego_is_yielded_to():
    """A 10 m bus parked 6 m to the side, 14 m ahead, pulls out across our lane at 2.5 m/s.
    It is too slow for a far-field straight-line prediction, but it is in the near field."""
    sl = SafetyLayer()
    d = None
    for k in range(30):
        t = k * DT
        bus = np.array([[14.0, -6.0 + 2.5 * t]])
        d = sl.step(t, (0, 0), 5.0, straight(), path_z=np.zeros(40), detections_xy=bus,
                    detection_sizes=[[10.0, 2.5]], v_target=8.0)
    assert d.reason == "yield"
    assert sl.objects.tracks[0].length == 10.0
    # the same slow mover far from our path is ignored
    sl = SafetyLayer()
    for k in range(30):
        t = k * DT
        d = sl.step(t, (0, 0), 5.0, straight(), path_z=np.zeros(40),
                    detections_xy=np.array([[60.0, -25.0 + 2.5 * t]]), v_target=8.0)
    assert d.reason == "clear"


def test_pass_a_stopped_bus_slowly_but_not_a_parked_car():
    def limit(length, width, x=20.0):
        sl = SafetyLayer()
        d = None
        for k in range(10):
            d = sl.step(k * DT, (0, 0), 8.0, straight(), path_z=np.zeros(40),
                        detections_xy=np.array([[x, 4.5]]), detection_sizes=[[length, width]])
        return d, sl
    bus, sl = limit(10.0, 2.5)                     # its rear end 15 m ahead: slowing down to it
    d = 20.0 - 5.0 - sl.front_offset
    assert bus.reason == "caution" and bus.v_allow == pytest.approx(math.sqrt(4.2 ** 2 + 2 * 3.0 * d), abs=0.3)
    alongside, _ = limit(10.0, 2.5, x=3.0)
    assert alongside.v_allow == pytest.approx(4.2)
    car, _ = limit(4.6, 1.9)
    assert car.reason == "clear"
