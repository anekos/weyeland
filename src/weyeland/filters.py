"""視線座標の平滑化と注視 (fixation) の検出。"""

import math
import statistics
from collections import deque
from dataclasses import dataclass


class _LowPass:
    def __init__(self) -> None:
        self.value: float | None = None

    def __call__(self, x: float, a: float) -> float:
        self.value = x if self.value is None else a * x + (1 - a) * self.value
        return self.value


class OneEuroFilter:
    """One Euro filter (Casiez et al., 2012)。

    ゆっくり動くときは強く平滑化し、速く動くときは遅れを抑える。
    """

    def __init__(
        self, min_cutoff: float = 1.0, beta: float = 0.01, d_cutoff: float = 1.0
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x = _LowPass()
        self._dx = _LowPass()
        self._t: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, t: float, x: float) -> float:
        if self._t is None or self._x.value is None:
            self._t = t
            return self._x(x, 1.0)
        dt = t - self._t
        if dt <= 0:
            return self._x.value
        self._t = t
        dx = (x - self._x.value) / dt
        edx = self._dx(dx, self._alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(edx)
        return self._x(x, self._alpha(cutoff, dt))

    def reset(self) -> None:
        self._x = _LowPass()
        self._dx = _LowPass()
        self._t = None


class PointFilter:
    def __init__(
        self, min_cutoff: float = 1.0, beta: float = 0.01, d_cutoff: float = 1.0
    ) -> None:
        self.fx = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self.fy = OneEuroFilter(min_cutoff, beta, d_cutoff)

    def __call__(self, t: float, x: float, y: float) -> tuple[float, float]:
        return self.fx(t, x), self.fy(t, y)

    def reset(self) -> None:
        self.fx.reset()
        self.fy.reset()


@dataclass(frozen=True)
class Fixation:
    x: float
    y: float
    start: float
    duration: float


class FixationDetector:
    """分散ベースの注視検出 (I-DT の簡易版)。

    直近の点がすべて重心から radius 以内にあり、それが min_duration 秒以上続いたら注視とみなす。
    重心の計算に使うのは直近 window 秒の点だけで、注視の開始時刻は別に覚えておく。
    """

    def __init__(
        self, radius: float = 80.0, min_duration: float = 0.15, window: float = 1.0
    ) -> None:
        self.radius = radius
        self.min_duration = min_duration
        self.window = window
        self._points: deque[tuple[float, float, float]] = deque()
        self._start: float | None = None

    def _centroid(self) -> tuple[float, float]:
        n = len(self._points)
        return (
            sum(p[1] for p in self._points) / n,
            sum(p[2] for p in self._points) / n,
        )

    def update(self, t: float, x: float, y: float) -> Fixation | None:
        self._points.append((t, x, y))
        if self._start is None:
            self._start = t
        while len(self._points) > 1 and t - self._points[0][0] > self.window:
            self._points.popleft()
        while len(self._points) > 1:
            cx, cy = self._centroid()
            if all(
                math.hypot(px - cx, py - cy) <= self.radius
                for _, px, py in self._points
            ):
                break
            self._points.popleft()
            self._start = self._points[0][0]
        duration = t - self._start
        if duration < self.min_duration:
            return None
        cx, cy = self._centroid()
        return Fixation(cx, cy, self._start, duration)

    def reset(self) -> None:
        self._points.clear()
        self._start = None


class BlinkDetector:
    """まぶたの開きが、直近 window 秒の中央値の ratio 倍を下回ったらまばたきとみなす。

    基準を固定値にすると、下のモニタを見てまぶたが下がったときにまばたき扱いになってしまう。
    直近の中央値と比べれば、視線を移したあと window 秒ほどで基準が追いつく。
    """

    def __init__(self, ratio: float = 0.6, window: float = 1.5) -> None:
        self.ratio = ratio
        self.window = window
        self._history: deque[tuple[float, float]] = deque()

    def update(self, t: float, openness: float) -> bool:
        self._history.append((t, openness))
        while t - self._history[0][0] > self.window:
            self._history.popleft()
        ref = statistics.median(v for _, v in self._history)
        return openness < ref * self.ratio

    def reset(self) -> None:
        self._history.clear()
