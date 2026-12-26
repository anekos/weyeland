import numpy as np
import pytest

from weyeland import features
from weyeland.features import EYE_IMAGE_LEFT, EYE_IMAGE_RIGHT, FEATURE_NAMES


def _points(iris_dx: float = 0.0, iris_dy: float = 0.0, angle: float = 0.0):
    """幅 40px の目を 2 つ置いた 478 点のランドマーク。"""
    pts = np.zeros((478, 2))
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    for idx, cx in ((EYE_IMAGE_LEFT, 100.0), (EYE_IMAGE_RIGHT, 200.0)):
        left, right, upper, lower, iris = idx
        local = {
            left: (-20, 0),
            right: (20, 0),
            upper: (0, -5),
            lower: (0, 5),
            iris: (iris_dx, iris_dy),
        }
        for i, p in local.items():
            pts[i] = rot @ np.array(p, dtype=float) + (cx, 100.0)
    return pts


def test_centered_iris():
    f = features.extract(_points(), np.eye(4))
    assert f.shape == (len(FEATURE_NAMES),)
    assert f[0] == pytest.approx(0.0)
    assert f[1] == pytest.approx(0.0)
    assert features.openness(f) == pytest.approx(10 / 40)


def test_iris_offset_normalized_by_eye_width():
    f = features.extract(_points(iris_dx=4, iris_dy=-2), np.eye(4))
    assert f[0] == pytest.approx(0.1)
    assert f[1] == pytest.approx(-0.05)


def test_invariant_to_head_roll_in_image():
    a = features.extract(_points(iris_dx=4, iris_dy=2), np.eye(4))
    b = features.extract(_points(iris_dx=4, iris_dy=2, angle=0.3), np.eye(4))
    assert b[:2] == pytest.approx(a[:2])


def test_head_pose():
    yaw = 0.2
    m = np.eye(4)
    m[:3, :3] = [
        [np.cos(yaw), 0, np.sin(yaw)],
        [0, 1, 0],
        [-np.sin(yaw), 0, np.cos(yaw)],
    ]
    m[:3, 3] = [1, 2, -60]
    y, p, r, tx, ty, tz = features.head_pose(m)
    assert y == pytest.approx(yaw)
    assert p == pytest.approx(0.0)
    assert r == pytest.approx(0.0)
    assert (tx, ty, tz) == (1, 2, -60)


def test_zero_width_eye():
    with pytest.raises(ValueError):
        features.extract(np.zeros((478, 2)), np.eye(4))
