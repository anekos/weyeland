"""観測 (ランドマーク) から、平滑化した画面上の視線座標を得る。"""

from dataclasses import dataclass

from weyeland.features import openness
from weyeland.filters import BlinkDetector, PointFilter
from weyeland.hyprland import Monitor, clamp_to_monitors
from weyeland.model import GazeModel
from weyeland.tracker import Observation


@dataclass(frozen=True)
class GazePoint:
    t: float
    x: float
    y: float
    raw_x: float
    raw_y: float


@dataclass
class FilterParams:
    min_cutoff: float = 0.4
    """静止時のカットオフ周波数 [Hz]。小さいほど滑らかになるが遅れる"""
    beta: float = 0.003
    """速度に応じてカットオフを上げる係数。大きいほど速い移動に追従する"""


class GazeEstimator:
    def __init__(
        self,
        model: GazeModel,
        monitors: list[Monitor],
        params: FilterParams | None = None,
    ) -> None:
        self.model = model
        self.monitors = monitors
        p = params or FilterParams()
        self.filter = PointFilter(min_cutoff=p.min_cutoff, beta=p.beta)
        self.blink = BlinkDetector()

    def update(self, obs: Observation) -> GazePoint | None:
        """まばたき中なら None。"""
        if self.blink.update(obs.t, openness(obs.features)):
            return None
        raw_x, raw_y = self.model.predict(obs.features)
        # 外れ値でフィルタが引きずられないよう、先にモニタの範囲に寄せる
        cx, cy = clamp_to_monitors(self.monitors, raw_x, raw_y)
        x, y = self.filter(obs.t, cx, cy)
        return GazePoint(t=obs.t, x=x, y=y, raw_x=raw_x, raw_y=raw_y)

    def reset(self) -> None:
        self.filter.reset()
        self.blink.reset()
