"""キャリブレーションのサンプルの保存と、そこからの学習。

サンプルは JSON Lines で追記していく。モニタごとに calibrate を実行すれば、
全モニタぶんのサンプルをまとめて 1 つのモデルに学習させられる。
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from weyeland.features import FEATURE_NAMES
from weyeland.model import FitReport, GazeModel

Array = NDArray[np.float64]

BLINK_RATIO = 0.6
"""まぶたの開きが、同じターゲット点での中央値のこの割合を下回るサンプルは、まばたきとして捨てる

ターゲットごとに比べるのは、下のほうを見るとまぶたが下がり、全体の中央値と比べると
まばたきでもないのに捨ててしまうから。
"""


@dataclass(frozen=True)
class Sample:
    session: str
    target_id: int
    target: tuple[float, float]
    features: Array

    def to_json(self) -> str:
        return json.dumps(
            {
                "session": self.session,
                "target_id": self.target_id,
                "target": list(self.target),
                "feature_names": list(FEATURE_NAMES),
                "features": self.features.tolist(),
            }
        )

    @classmethod
    def from_json(cls, line: str) -> "Sample":
        d = json.loads(line)
        if tuple(d["feature_names"]) != FEATURE_NAMES:
            raise ValueError("sample has different features; run calibrate --reset")
        tx, ty = d["target"]
        return cls(
            session=d["session"],
            target_id=int(d["target_id"]),
            target=(float(tx), float(ty)),
            features=np.array(d["features"], dtype=np.float64),
        )


def append(path: Path, samples: list[Sample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for s in samples:
            f.write(s.to_json() + "\n")


def load(path: Path) -> list[Sample]:
    if not path.exists():
        return []
    return [Sample.from_json(line) for line in path.read_text().splitlines() if line]


def to_arrays(samples: list[Sample]) -> tuple[Array, Array, NDArray[np.int64]]:
    """(features, targets, groups)。groups はセッションとターゲット点の組ごとの番号。"""
    keys: dict[tuple[str, int], int] = {}
    groups = [keys.setdefault((s.session, s.target_id), len(keys)) for s in samples]
    return (
        np.array([s.features for s in samples], dtype=np.float64),
        np.array([s.target for s in samples], dtype=np.float64),
        np.array(groups, dtype=np.int64),
    )


def drop_blinks(samples: list[Sample]) -> list[Sample]:
    idx = FEATURE_NAMES.index("openness")
    by_target: dict[tuple[str, int], list[float]] = {}
    for s in samples:
        by_target.setdefault((s.session, s.target_id), []).append(s.features[idx])
    medians = {k: float(np.median(v)) for k, v in by_target.items()}
    return [
        s
        for s in samples
        if s.features[idx] >= medians[(s.session, s.target_id)] * BLINK_RATIO
    ]


def fit(samples: list[Sample]) -> tuple[GazeModel, FitReport]:
    f, t, g = to_arrays(drop_blinks(samples))
    return GazeModel.fit(f, t, g)
