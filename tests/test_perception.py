import math

import numpy as np
import pytest

from av.perception import (LidarTargetPerception, LidarVehicleDetector, SensorDegradation,
                           TargetAssociator, fit_box, transform_points)

MOUNT = 2.5   # sensor height above the ground, m


def ground(rng, n=3000, r=45.0):
    xy = rng.uniform(-r, r, (n, 2))
    return np.column_stack([xy, np.full(n, -MOUNT) + rng.normal(0, 0.02, n), np.ones(n)])


def car(cx, cy, yaw=0.0, length=4.6, width=1.9, height=1.5, step=0.12, rng=None):
    """Points on the faces of a box car that a sensor at the origin can see."""
    u = np.array([math.cos(yaw), math.sin(yaw)])
    v = np.array([-u[1], u[0]])
    c = np.array([cx, cy])
    pts = []
    for z in np.arange(0.4, height, 0.25):
        for s in np.arange(-length / 2, length / 2, step):
            for side in (-1, 1):   # long faces
                p = c + s * u + side * width / 2 * v
                n = side * v
                if n @ (p - c) > 0 and n @ p < 0:
                    pts.append([*p, z - MOUNT])
        for s in np.arange(-width / 2, width / 2, step):
            for side in (-1, 1):   # end faces
                p = c + side * length / 2 * u + s * v
                n = side * u
                if n @ p < 0:
                    pts.append([*p, z - MOUNT])
    pts = np.array(pts)
    if rng is not None:
        pts[:, :2] += rng.normal(0, 0.02, (len(pts), 2))
    return np.column_stack([pts, np.ones(len(pts))])


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_ground_only_gives_no_detections(rng):
    assert LidarVehicleDetector(mount_height=MOUNT).detect(ground(rng)) == []


def test_ego_self_hits_are_removed(rng):
    roof = np.column_stack([rng.uniform(-2, 2, (200, 2)) * [1, 0.5], np.full(200, -1.2), np.ones(200)])
    assert LidarVehicleDetector(mount_height=MOUNT).detect(roof) == []


def near_face(cx, cy, yaw=0.0, length=4.6):
    """Centre of the end face nearest the sensor at the origin (rear face of a car ahead)."""
    u = np.array([math.cos(yaw), math.sin(yaw)])
    a, b = np.array([cx, cy]) - u * length / 2, np.array([cx, cy]) + u * length / 2
    return a if np.linalg.norm(a) <= np.linalg.norm(b) else b


@pytest.mark.parametrize("reference,tol", [("rear", 0.15), ("center", 0.35), ("bbox", 2.5), ("centroid", 2.5)])
def test_car_ahead_reference_point(rng, reference, tol):
    pts = np.vstack([ground(rng), car(20.0, 0.5, rng=rng)])
    dets = LidarVehicleDetector(mount_height=MOUNT, reference=reference).detect(pts)
    assert len(dets) == 1
    truth = near_face(20.0, 0.5) if reference == "rear" else [20.0, 0.5]
    assert np.linalg.norm(dets[0].center - truth) < tol
    assert np.linalg.norm(dets[0].vehicle_center - [20.0, 0.5]) < 0.35
    assert dets[0].extent[0] < 2.5   # only the rear face is visible


@pytest.mark.parametrize("cx,cy,yaw", [(12.0, -6.0, 0.3), (15.0, 5.0, -0.4), (-14.0, 3.0, 0.2)])
def test_car_seen_at_an_angle(rng, cx, cy, yaw):
    pts = np.vstack([ground(rng), car(cx, cy, yaw=yaw, rng=rng)])
    dets = LidarVehicleDetector(mount_height=MOUNT).detect(pts)
    assert len(dets) == 1
    assert np.linalg.norm(dets[0].center - near_face(cx, cy, yaw)) < 0.3
    assert np.linalg.norm(dets[0].vehicle_center - [cx, cy]) < 0.5


def test_non_vehicle_shapes_rejected(rng):
    pole = np.column_stack([np.full(40, 10.0) + rng.normal(0, 0.05, 40), np.full(40, 3.0),
                            np.linspace(-2.0, 1.0, 40), np.ones(40)])
    wall = np.column_stack([np.full(400, 15.0), np.linspace(-10, 10, 400), np.full(400, -1.0), np.ones(400)])
    low = car(10.0, 0.0, height=0.7)   # kerb-height clutter
    det = LidarVehicleDetector(mount_height=MOUNT)
    assert det.detect(pole) == [] and det.detect(wall) == [] and det.detect(low) == []


def test_two_cars_are_separate_clusters(rng):
    pts = np.vstack([ground(rng), car(15.0, 0.0, rng=rng), car(15.0, 4.0, rng=rng)])
    assert len(LidarVehicleDetector(mount_height=MOUNT).detect(pts)) == 2


def test_fit_box_rotated_rectangle(rng):
    yaw = 0.6
    u = np.array([math.cos(yaw), math.sin(yaw)]); v = np.array([-u[1], u[0]])
    xy = (rng.uniform(-2.0, 2.0, (500, 1)) * u + rng.uniform(-0.8, 0.8, (500, 1)) * v) + [5.0, 2.0]
    c, ax, _, length, width = fit_box(xy)
    assert np.linalg.norm(c - [5.0, 2.0]) < 0.1
    assert abs(length - 4.0) < 0.15 and abs(width - 1.6) < 0.15
    assert abs(abs(ax @ u) - 1.0) < 0.01


def test_transform_points_roundtrip():
    a = 0.4
    M = np.array([[math.cos(a), -math.sin(a), 0, 10], [math.sin(a), math.cos(a), 0, -3],
                  [0, 0, 1, 2.5], [0, 0, 0, 1]])
    p = np.array([[1.0, 2.0], [-4.0, 0.5]])
    w = transform_points(M, p)
    assert np.allclose(transform_points(np.linalg.inv(M), w), p)
    assert np.allclose(transform_points(M, p[0]), w[0])


def test_degradation_fov_range_dropout_noise(rng):
    pts = np.vstack([ground(rng), car(20.0, 0.0), car(-15.0, 0.0), car(30.0, -10.0)])
    raw = LidarVehicleDetector(mount_height=MOUNT).detect(pts)
    assert len(raw) == 3
    kept = SensorDegradation(fov_deg=90, max_range=25).apply(raw)
    assert [round(d.vehicle_center[0]) for d in kept] == [20]
    assert SensorDegradation(dropout_prob=1.0).apply(raw) == []
    noisy = SensorDegradation(position_std=0.5, seed=1).apply(raw)
    assert all(d.measured is not None and not np.allclose(d.measured, d.center) for d in noisy)


def test_pipeline_tracks_lead_and_ignores_neighbour(rng):
    """Ego and lead drive +x at 10 m/s, a car in the next lane is closer; target must stay the lead."""
    per = LidarTargetPerception(LidarVehicleDetector(mount_height=MOUNT))
    ids = []
    for k in range(40):
        t = 0.05 * k
        ego_x = 10.0 * t
        M = np.eye(4); M[0, 3] = ego_x; M[2, 3] = MOUNT
        lead_rel = 18.0 + 2.0 * t            # lead pulling away slowly
        side_rel = 8.0 - 4.0 * t             # neighbour in the left lane falling back
        pts = np.vstack([ground(rng, 1000), car(lead_rel, 0.0, rng=rng), car(side_rel, -3.6, rng=rng)])
        if k in (10, 11, 12):                # occlusion: the lead disappears for 3 ticks
            pts = np.vstack([ground(rng, 1000), car(side_rel, -3.6, rng=rng)])
        m = per.step(pts, M, t)
        if k in (10, 11, 12):
            assert not m.detected and m.acquired
            continue
        assert m.detected
        assert abs(m.z[1]) < 0.5 and abs(m.z[0] - (ego_x + lead_rel - 2.3)) < 0.2   # rear face
        ids.append(m.new_target)
    assert ids[0] and not any(ids[1:])


def test_target_reacquired_after_timeout(rng):
    a = TargetAssociator(lost_timeout=1.0)
    per = LidarTargetPerception(LidarVehicleDetector(mount_height=MOUNT), associator=a)
    M = np.eye(4); M[2, 3] = MOUNT
    assert per.step(car(15.0, 0.0), M, 0.0).new_target
    assert not per.step(ground(rng), M, 0.5).detected
    assert per.step(ground(rng), M, 2.0).acquired is False
    assert per.step(car(25.0, 0.0), M, 2.05).new_target


def test_detection_filter_applied(rng):
    per = LidarTargetPerception(LidarVehicleDetector(mount_height=MOUNT))
    M = np.eye(4); M[2, 3] = MOUNT
    m = per.step(car(15.0, 0.0), M, 0.0, detection_filter=lambda d: False)
    assert len(m.detections_raw) == 1 and m.detections == [] and not m.detected


# ------------------------------------------------------------------
# Ray-cast model of the config.yaml LiDAR (32 ch, -30..+10 deg, 10k points/sweep, 2.5 m mount)
# ------------------------------------------------------------------
def raycast_sweep(cars, rng, channels=32, upper=10.0, lower=-30.0, pts_per_sweep=10000, max_r=50.0):
    n_az = pts_per_sweep // channels
    elev = np.radians(np.linspace(lower, upper, channels))
    az = np.radians(np.arange(n_az) * 360.0 / n_az + rng.uniform(0, 360.0 / n_az))
    E, A = np.meshgrid(elev, az, indexing="ij")
    d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
    t = np.full(len(d), np.inf)
    down = d[:, 2] < -1e-6
    t[down] = -MOUNT / d[down, 2]
    for cx, cy, yaw, L, W, H in cars:
        c, s = math.cos(yaw), math.sin(yaw)
        o = np.array([-cx * c - cy * s, cx * s - cy * c, MOUNT])
        dl = np.column_stack([d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c, d[:, 2]])
        lo, hi = np.array([-L / 2, -W / 2, 0.25]), np.array([L / 2, W / 2, H])
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (lo - o) / dl, (hi - o) / dl
        tn, tf = np.nanmax(np.minimum(t1, t2), 1), np.nanmin(np.maximum(t1, t2), 1)
        hit = (tn <= tf) & (tn > 0) & (tn < t)
        t = np.where(hit, tn, t)
    ok = np.isfinite(t) & (t < max_r)
    p = d[ok] * t[ok, None]
    return np.column_stack([p, np.ones(len(p))])


@pytest.mark.parametrize("r", [6.0, 9.0, 12.0, 15.0, 20.0, 25.0, 30.0])
def test_raycast_car_ahead_single_accurate_detection(rng, r):
    """Regression: roof stripes of a car below the sensor must not become phantom vehicles,
    and a rear face + roof stripe blob must not be completed sideways."""
    for _ in range(5):
        dets = LidarVehicleDetector(mount_height=MOUNT).detect(raycast_sweep([(r, 0.0, 0.0, 4.6, 1.9, 1.5)], rng))
        assert len(dets) == 1, [(d.center, d.num_points) for d in dets]
        err = dets[0].center - [r - 2.3, 0.0]      # rear face
        assert abs(err[0]) < 0.1 and abs(err[1]) < 0.8
        assert np.linalg.norm(dets[0].vehicle_center - [r, 0.0]) < 0.8


def test_raycast_two_cars_in_queue_stay_separate(rng):
    cars = [(10.0, 0.0, 0.0, 4.6, 1.9, 1.5), (16.5, 0.0, 0.0, 4.6, 1.9, 1.5)]   # 1.9 m bumper gap
    dets = LidarVehicleDetector(mount_height=MOUNT).detect(raycast_sweep(cars, rng))
    assert len(dets) == 2
    assert np.linalg.norm(dets[0].center - [7.7, 0.0]) < 0.3


@pytest.mark.parametrize("length", [3.9, 4.6, 5.2])
def test_raycast_rear_face_has_no_vehicle_size_bias(rng, length):
    """The rear face is measured directly; the completed centre is off by (length - 4.6) / 2."""
    rear_err, center_err = [], []
    for r in (10.0, 20.0, 30.0):
        for _ in range(4):
            sweep = raycast_sweep([(r, 0.0, 0.0, length, 1.9, 1.5)], rng)
            (d,) = LidarVehicleDetector(mount_height=MOUNT).detect(sweep)
            rear_err.append(d.center[0] - (r - length / 2))
            center_err.append(d.vehicle_center[0] - r)
    assert np.max(np.abs(rear_err)) < 0.05
    assert abs(np.mean(center_err) - (4.6 - length) / 2) < 0.05
