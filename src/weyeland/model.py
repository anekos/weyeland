"""特徴量から画面座標への回帰モデル。

特徴量を標準化したうえで、一次の項すべてと、先頭 QUADRATIC_FEATURES 個の二次の項を使う
ridge 回帰をする。正則化の強さは、ターゲット点ごとに 1 つずつ抜く交差検証で選ぶ。
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from weyeland.features import FEATURE_NAMES, QUADRATIC_FEATURES

Array = NDArray[np.float64]

ALPHAS = (1e-3, 1e-2, 1e-1, 1.0, 3.0, 10.0, 30.0, 100.0)


def design(z: Array) -> Array:
    """標準化済みの特徴量 (n, k) から計画行列を作る。先頭列はバイアス。"""
    n = z.shape[0]
    cols = [np.ones((n, 1)), z]
    q = min(QUADRATIC_FEATURES, z.shape[1])
    for i in range(q):
        for j in range(i, q):
            cols.append((z[:, i] * z[:, j])[:, None])
    return np.hstack(cols)


def _ridge(x: Array, y: Array, alpha: float) -> Array:
    penalty = alpha * np.eye(x.shape[1])
    penalty[0, 0] = 0.0  # バイアスには罰則をかけない
    result: Array = np.linalg.solve(x.T @ x + penalty, x.T @ y)
    return result


@dataclass
class FitReport:
    alpha: float
    cv_error: float
    """交差検証での平均誤差 (画面座標の単位、つまり論理ピクセル)"""
    train_error: float
    n_samples: int
    n_targets: int


@dataclass
class GazeModel:
    mean: Array
    std: Array
    coef: Array
    """(計画行列の列数, 2)"""
    feature_names: tuple[str, ...] = FEATURE_NAMES
    report: FitReport | None = None
    """学習したときの成績 (check で表示する)"""

    @classmethod
    def fit(
        cls, features: Array, targets: Array, groups: NDArray[np.int64]
    ) -> tuple["GazeModel", FitReport]:
        """features (n, k)、targets (n, 2)、groups (n,) はターゲット点の番号。"""
        if len(features) != len(targets) or len(features) != len(groups):
            raise ValueError("length mismatch")
        unique = np.unique(groups)
        if len(unique) < 3:
            raise ValueError("need at least 3 calibration targets")
        mean = features.mean(axis=0)
        std = features.std(axis=0)
        std[std < 1e-9] = 1.0
        x = design((features - mean) / std)

        best: tuple[float, float] | None = None
        for alpha in ALPHAS:
            errors = []
            for g in unique:
                test = groups == g
                w = _ridge(x[~test], targets[~test], alpha)
                errors.append(np.linalg.norm(x[test] @ w - targets[test], axis=1))
            err = float(np.concatenate(errors).mean())
            if best is None or err < best[1]:
                best = (alpha, err)
        assert best is not None
        alpha, cv_error = best
        coef = _ridge(x, targets, alpha)
        train_error = float(np.linalg.norm(x @ coef - targets, axis=1).mean())
        report = FitReport(
            alpha=alpha,
            cv_error=cv_error,
            train_error=train_error,
            n_samples=len(features),
            n_targets=len(unique),
        )
        return cls(mean=mean, std=std, coef=coef, report=report), report

    def predict(self, features: Array) -> tuple[float, float]:
        z = ((features - self.mean) / self.std)[None, :]
        x, y = (design(z) @ self.coef)[0]
        return float(x), float(y)

    def to_dict(self) -> dict[str, object]:
        return {
            "feature_names": list(self.feature_names),
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "coef": self.coef.tolist(),
            "report": asdict(self.report) if self.report else None,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GazeModel":
        names = tuple(str(n) for n in d["feature_names"])
        if names != FEATURE_NAMES:
            raise ValueError("model was trained with different features; recalibrate")
        return cls(
            mean=np.array(d["mean"], dtype=np.float64),
            std=np.array(d["std"], dtype=np.float64),
            coef=np.array(d["coef"], dtype=np.float64),
            feature_names=names,
            report=FitReport(**d["report"]) if d.get("report") else None,
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1))

    @classmethod
    def load(cls, path: Path) -> "GazeModel":
        return cls.from_dict(json.loads(path.read_text()))
