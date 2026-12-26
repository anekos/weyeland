import numpy as np

from weyeland.eyes import ThresholdEyes
from weyeland.features import EYE_IMAGE_LEFT, EYE_IMAGE_RIGHT
from weyeland.gesture import GestureDetector, GestureKind
from weyeland.tracker import Observation

FPS = 30
OPEN = 0.3
CLOSED = 0.05


def _obs(t: float, left: float, right: float) -> Observation:
    """本人の左目と右目のまぶたの開きが left、right になるランドマーク。"""
    points = np.zeros((478, 2))
    for eye, (cx, opening) in (
        (EYE_IMAGE_RIGHT, (300.0, left)),  # 画像の右に写るのが本人の左目
        (EYE_IMAGE_LEFT, (100.0, right)),
    ):
        corner_l, corner_r, upper, lower, iris = eye
        points[corner_l] = (cx - 50, 100)
        points[corner_r] = (cx + 50, 100)
        points[upper] = (cx, 100 - 50 * opening)
        points[lower] = (cx, 100 + 50 * opening)
        points[iris] = (cx, 100)
    return Observation(t=t, points=points, matrix=np.eye(4), features=np.zeros(9))


class Driver:
    """目の開きを 1 フレームずつ流し、出たジェスチャを集める。"""

    def __init__(self) -> None:
        self.d = GestureDetector()
        self.eyes = ThresholdEyes()
        self.i = 0
        self.got: list[GestureKind] = []

    def run(self, seconds: float, left: float = OPEN, right: float = OPEN) -> None:
        for _ in range(round(seconds * FPS)):
            t = self.i / FPS
            g = self.d.update(t, *self.eyes.update(_obs(t, left, right)))
            if g is not None:
                self.got.append(g.kind)
            self.i += 1


def _warm() -> Driver:
    d = Driver()
    d.run(1.0)
    return d


def test_normal_blink_is_nothing() -> None:
    d = _warm()
    d.run(0.1, CLOSED, CLOSED)
    d.run(2.0)
    assert d.got == []


def test_long_blink() -> None:
    d = _warm()
    d.run(0.6, CLOSED, CLOSED)
    d.run(0.2)
    assert d.got == [GestureKind.LONG_BLINK]


def test_too_long_closed_is_nothing() -> None:
    d = _warm()
    d.run(3.0, CLOSED, CLOSED)
    d.run(0.2)
    assert d.got == []


def test_double_blink() -> None:
    d = _warm()
    d.run(0.1, CLOSED, CLOSED)
    d.run(0.2)
    d.run(0.1, CLOSED, CLOSED)
    d.run(0.2)
    assert d.got == [GestureKind.DOUBLE_BLINK]


def test_blinks_far_apart_are_not_double() -> None:
    d = _warm()
    d.run(0.1, CLOSED, CLOSED)
    d.run(1.5)
    d.run(0.1, CLOSED, CLOSED)
    d.run(0.2)
    assert d.got == []


def test_wink_left_and_right() -> None:
    d = _warm()
    d.run(0.4, left=CLOSED)
    d.run(0.3)
    d.run(0.4, right=CLOSED)
    d.run(0.3)
    assert d.got == [GestureKind.WINK_LEFT, GestureKind.WINK_RIGHT]


def test_blink_starting_with_one_eye_is_blink() -> None:
    # 片目が 1 フレーム先に閉じても、両目のまばたきとして扱う
    d = _warm()
    d.run(1 / FPS, left=CLOSED)
    d.run(0.5, CLOSED, CLOSED)
    d.run(0.2)
    assert d.got == [GestureKind.LONG_BLINK]


def test_relative_to_each_eyes_baseline() -> None:
    # 右目がもともと細くても、普段の値なら閉じたとはみなさない
    d = Driver()
    d.run(1.0, OPEN, 0.15)
    d.run(1.0, OPEN, 0.15)
    assert d.got == []
    d.run(0.4, OPEN, 0.03)
    d.run(0.3, OPEN, 0.15)
    assert d.got == [GestureKind.WINK_RIGHT]
