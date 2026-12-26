"""顔のランドマークから、視線の回帰に使う特徴量を取り出す。

ランドマークの番号は MediaPipe Face Landmarker (478 点) のもの。
目ごとに、画像上で左の目尻、右の目尻、上まぶた、下まぶた、虹彩中心の順に並べる。
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

# 画像の左側に写る目 (本人の右目)
EYE_IMAGE_LEFT = (33, 133, 159, 145, 468)
# 画像の右側に写る目 (本人の左目)
EYE_IMAGE_RIGHT = (362, 263, 386, 374, 473)

FEATURE_NAMES = (
    "eye_x",
    "eye_y",
    "yaw",
    "pitch",
    "roll",
    "tx",
    "ty",
    "tz",
    "openness",
)
# 回帰で二次の項まで使う特徴量の数 (FEATURE_NAMES の先頭から)
QUADRATIC_FEATURES = 4

Array = NDArray[np.float64]


@dataclass(frozen=True)
class EyeFeature:
    x: float
    """目尻を結ぶ線に沿った虹彩の位置 (目の幅で正規化)"""
    y: float
    """目尻を結ぶ線に垂直な方向の虹彩の位置 (画像の下向きが正、目の幅で正規化)"""
    openness: float
    """まぶたの開き (目の幅で正規化)"""


def eye_feature(points: Array, index: tuple[int, int, int, int, int]) -> EyeFeature:
    """points は (N, 2) のピクセル座標。縦横比が保たれていればよい。"""
    left, right, upper, lower, iris = (points[i] for i in index)
    origin = (left + right) / 2
    axis = right - left
    width = float(np.linalg.norm(axis))
    if width <= 0:
        raise ValueError("eye width is zero")
    x_hat = axis / width
    y_hat = np.array([-x_hat[1], x_hat[0]])
    d = iris - origin
    return EyeFeature(
        x=float(d @ x_hat) / width,
        y=float(d @ y_hat) / width,
        openness=float(np.linalg.norm(lower - upper)) / width,
    )


def head_pose(matrix: Array) -> tuple[float, float, float, float, float, float]:
    """顔の変換行列 (4x4) から (yaw, pitch, roll, tx, ty, tz) を返す。角度はラジアン。"""
    r = matrix[:3, :3]
    yaw = float(np.arcsin(np.clip(-r[2, 0], -1.0, 1.0)))
    pitch = float(np.arctan2(r[2, 1], r[2, 2]))
    roll = float(np.arctan2(r[1, 0], r[0, 0]))
    tx, ty, tz = (float(v) for v in matrix[:3, 3])
    return yaw, pitch, roll, tx, ty, tz


def extract(points: Array, matrix: Array) -> Array:
    """FEATURE_NAMES の順に並んだ特徴量のベクトルを返す。"""
    a = eye_feature(points, EYE_IMAGE_LEFT)
    b = eye_feature(points, EYE_IMAGE_RIGHT)
    yaw, pitch, roll, tx, ty, tz = head_pose(matrix)
    return np.array(
        [
            (a.x + b.x) / 2,
            (a.y + b.y) / 2,
            yaw,
            pitch,
            roll,
            tx,
            ty,
            tz,
            (a.openness + b.openness) / 2,
        ]
    )


def eye_openness(points: Array) -> tuple[float, float]:
    """本人の (左目, 右目) のまぶたの開き。カメラの映像は左右反転していない前提。"""
    left = eye_feature(points, EYE_IMAGE_RIGHT).openness
    right = eye_feature(points, EYE_IMAGE_LEFT).openness
    return left, right


def openness(features: Array) -> float:
    return float(features[FEATURE_NAMES.index("openness")])
