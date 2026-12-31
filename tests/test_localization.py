import math

import numpy as np
import pytest

from av.localization import PoseNoise


def test_gauss_markov_error_has_the_configured_spread_and_memory():
    pn = PoseNoise(position_std=0.3, heading_std_deg=1.0, tau=5.0, seed=1)
    errs = np.array([pn.step(0.05 * k).copy() for k in range(40000)])
    assert np.std(errs[:, 0]) == pytest.approx(0.3, rel=0.15)
    assert np.std(errs[:, 2]) == pytest.approx(math.radians(1.0), rel=0.15)
    # correlation after one tau ~ e^-1
    lag = 100
    c = np.corrcoef(errs[:-lag, 1], errs[lag:, 1])[0, 1]
    assert c == pytest.approx(math.exp(-1), abs=0.12)


def test_perturbed_pose_moves_a_far_point_across_the_line_of_sight():
    pn = PoseNoise(seed=0)
    pn.err = np.array([0.0, 0.0, math.radians(1.0)])
    pn._t = 0.0
    pn.tau = 1e9                                   # freeze the error for this check
    pn.position_std = pn.heading_std = 0.0
    M = np.eye(4)
    Me = pn.perturb(M, 0.0)
    z = Me @ np.array([25.0, 0.0, 0.0, 1.0])       # point 25 m ahead
    assert z[0] == pytest.approx(25.0, abs=0.01)
    assert z[1] == pytest.approx(25.0 * math.radians(1.0), rel=0.01)   # ~0.44 m sideways


def test_covariance_grows_across_the_line_of_sight_with_range():
    pn = PoseNoise(position_std=0.3, heading_std_deg=1.0)
    near, far = pn.covariance([5.0, 0.0], [0, 0]), pn.covariance([25.0, 0.0], [0, 0])
    assert near[0, 0] == pytest.approx(0.09) and far[0, 0] == pytest.approx(0.09)   # along: offset only
    assert far[1, 1] == pytest.approx(0.09 + (25 * math.radians(1.0)) ** 2)
    assert far[1, 1] > near[1, 1]
    assert np.allclose(PoseNoise(enabled=False).covariance([25.0, 0.0], [0, 0]), 0.0)
