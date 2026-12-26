"""まばたきとウインクのジェスチャを検出する。

目ごとに閉じているかどうか (weyeland.eyes で判定する) の移り変わりから、ジェスチャを決める。
"""

from dataclasses import dataclass
from enum import StrEnum


class GestureKind(StrEnum):
    LONG_BLINK = "long_blink"
    """両目を長めに閉じる"""
    DOUBLE_BLINK = "double_blink"
    """短いまばたきを 2 回続ける"""
    WINK_LEFT = "wink_left"
    """左目 (本人から見て) だけを閉じる"""
    WINK_RIGHT = "wink_right"


@dataclass(frozen=True)
class Gesture:
    kind: GestureKind
    start: float
    """目を閉じ始めた時刻。視線の位置はこれより前のものを使う"""
    end: float


@dataclass
class GestureParams:
    long_blink: float = 0.4
    """これ以上両目を閉じていたら長いまばたき [秒]。普段のまばたきは 0.1〜0.15 秒"""
    double_blink: float = 0.5
    """短いまばたきの間隔がこれ以内なら、ダブルまばたき [秒]"""
    wink: float = 0.25
    """これ以上片目だけを閉じていたらウインク [秒]"""
    min_closed: float = 0.04
    """これより短く閉じたのは、ノイズとして数えない [秒]"""
    max_closed: float = 2.0
    """これより長く閉じたのは、ジェスチャとみなさない (よそ見、居眠り) [秒]"""
    close_ratio: float = 0.55
    """calibrate-eyes をしていないとき: 開きが基準のこの割合を下回ったら閉じたとみなす"""
    open_ratio: float = 0.75
    """calibrate-eyes をしていないとき: 閉じたあと、基準のこの割合を上回ったら開いたとみなす"""


class GestureDetector:
    def __init__(self, params: GestureParams | None = None) -> None:
        self.params = params or GestureParams()
        self._start: float | None = None
        """どちらかの目を閉じ始めた時刻"""
        self._both = False
        """閉じている間に、一度でも両目が閉じたか"""
        self._which: str | None = None
        """片目だけを閉じたとき、その目 ("left" か "right")"""
        self._last_short: float | None = None
        """直前の短いまばたきが終わった時刻"""

    def update(self, t: float, lc: bool, rc: bool) -> Gesture | None:
        """本人の左目と右目が閉じているかを渡す。ジェスチャが終わったフレームで返す。"""
        if lc or rc:
            if self._start is None:
                self._start = t
                self._both = False
                self._which = None
            if lc and rc:
                self._both = True
            elif not self._both:
                which = "left" if lc else "right"
                # 途中で閉じる目が入れ替わったら、ウインクではない
                self._which = which if self._which in (None, which) else "mixed"
            return None
        if self._start is None:
            return None

        start, self._start = self._start, None
        d = t - start
        p = self.params
        if d < p.min_closed or d > p.max_closed:
            return None
        if not self._both:
            if self._which == "left" and d >= p.wink:
                return Gesture(GestureKind.WINK_LEFT, start, t)
            if self._which == "right" and d >= p.wink:
                return Gesture(GestureKind.WINK_RIGHT, start, t)
            return None
        if d >= p.long_blink:
            self._last_short = None
            return Gesture(GestureKind.LONG_BLINK, start, t)
        if self._last_short is not None and start - self._last_short <= p.double_blink:
            self._last_short = None
            return Gesture(GestureKind.DOUBLE_BLINK, start, t)
        self._last_short = t
        return None

    def reset(self) -> None:
        self._start = None
        self._last_short = None
