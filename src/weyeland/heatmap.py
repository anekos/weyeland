"""`weyeland run --record` の記録からヒートマップを描く。"""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from weyeland.hyprland import Rect

Image = NDArray[np.uint8]
Array = NDArray[np.float64]


@dataclass
class Record:
    monitors: list[Rect]
    points: Array
    """(n, 2) の視線座標"""
    fixation: NDArray[np.bool_]


def load(path: Path) -> Record:
    monitors: list[Rect] = []
    points: list[tuple[float, float]] = []
    fixation: list[bool] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if d.get("type") == "monitors":
            # 何回分も追記されていたら、最後のレイアウトを使う
            monitors = [Rect(m["x"], m["y"], m["w"], m["h"]) for m in d["monitors"]]
        elif d.get("type") == "gaze":
            points.append((d["x"], d["y"]))
            fixation.append(bool(d.get("fixation")))
    return Record(
        monitors=monitors,
        points=np.array(points, dtype=np.float64).reshape(-1, 2),
        fixation=np.array(fixation, dtype=np.bool_),
    )


def bounds(monitors: list[Rect], points: Array) -> Rect:
    if monitors:
        x0 = min(m.x for m in monitors)
        y0 = min(m.y for m in monitors)
        x1 = max(m.x + m.width for m in monitors)
        y1 = max(m.y + m.height for m in monitors)
    elif len(points):
        (x0, y0), (x1, y1) = points.min(axis=0), points.max(axis=0) + 1
    else:
        raise ValueError("no monitors and no points")
    return Rect(float(x0), float(y0), float(x1 - x0), float(y1 - y0))


def density(points: Array, area: Rect, scale: float, sigma: float) -> Array:
    """scale 倍に縮めた画像上での視線の密度。sigma の単位は論理ピクセル。"""
    w = max(1, round(area.width * scale))
    h = max(1, round(area.height * scale))
    grid = np.zeros((h, w), dtype=np.float64)
    if len(points):
        xs = ((points[:, 0] - area.x) * scale).astype(int)
        ys = ((points[:, 1] - area.y) * scale).astype(int)
        ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        np.add.at(grid, (ys[ok], xs[ok]), 1.0)
    s = max(0.5, sigma * scale)
    blurred = cv2.GaussianBlur(grid, (0, 0), sigmaX=s, sigmaY=s)
    return np.asarray(blurred, dtype=np.float64)


def render(
    record: Record,
    scale: float = 0.5,
    sigma: float = 40.0,
    fixations_only: bool = False,
    background: Image | None = None,
) -> Image:
    pts = record.points[record.fixation] if fixations_only else record.points
    area = bounds(record.monitors, record.points)
    d = density(pts, area, scale, sigma)
    h, w = d.shape
    norm = d / d.max() if d.max() > 0 else d
    heat = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    if background is not None:
        base = cv2.resize(background, (w, h), interpolation=cv2.INTER_AREA)
    else:
        base = np.full((h, w, 3), 32, dtype=np.uint8)
    alpha = np.clip(norm * 1.5, 0, 0.75)[:, :, None]
    out = (base * (1 - alpha) + heat * alpha).astype(np.uint8)
    for m in record.monitors:
        p0 = (round((m.x - area.x) * scale), round((m.y - area.y) * scale))
        p1 = (
            round((m.x + m.width - area.x) * scale) - 1,
            round((m.y + m.height - area.y) * scale) - 1,
        )
        cv2.rectangle(out, p0, p1, (200, 200, 200), 1)
    result: Image = out
    return result


def run(
    record_path: Path,
    output: Path,
    scale: float,
    sigma: float,
    fixations_only: bool,
    background_path: Path | None,
) -> int:
    record = load(record_path)
    background = None
    if background_path:
        img = cv2.imread(str(background_path))
        if img is None:
            raise ValueError(f"cannot read {background_path}")
        background = np.asarray(img, dtype=np.uint8)
    image = render(record, scale, sigma, fixations_only, background)
    if not cv2.imwrite(str(output), image):
        raise ValueError(f"cannot write {output}")
    print(f"{len(record.points)} points -> {output}")
    return 0
