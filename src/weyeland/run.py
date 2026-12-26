"""視線推定のループ。カーソル操作、フォーカス切替、座標の出力と記録をする。

出力 (stdout と記録ファイル) は JSON Lines。
1 行目が {"type": "monitors", ...} で、そのあとに {"type": "gaze", ...} が続く。
SIGUSR1 でカーソル操作とフォーカス切替を一時停止・再開する
(例: hyprland.conf に `bind = SUPER, G, exec, pkill -USR1 -f weyeland`)。
"""

import json
import math
import signal
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from weyeland.camera import Camera
from weyeland.filters import Fixation, FixationDetector
from weyeland.gaze import FilterParams, GazeEstimator, GazePoint
from weyeland.hyprland import (
    Client,
    Hyprland,
    HyprlandError,
    Monitor,
    client_at,
    visible_clients,
)
from weyeland.model import GazeModel
from weyeland.tracker import FaceTracker


@dataclass
class Options:
    cursor: str | None = None
    """None、"fixation" (注視したときだけ動かす)、"continuous" (視線に常に追従する)"""
    focus: bool = False
    focus_dwell: float = 0.6
    """フォーカスを移すまでに必要な注視の秒数"""
    cursor_min_move: float = 40.0
    """移動量がこの論理ピクセル数より小さければカーソルを動かさない"""
    fixation_radius: float = 80.0
    fixation_min_duration: float = 0.15
    print_: bool = False
    record: Path | None = None
    filter: FilterParams | None = None
    face_lost_reset: float = 0.5
    """顔をこの秒数見失ったら、フィルタをリセットする"""


class Paused:
    def __init__(self) -> None:
        self.value = False
        signal.signal(signal.SIGUSR1, self._toggle)

    def _toggle(self, *_: object) -> None:
        self.value = not self.value
        print("paused" if self.value else "resumed", file=sys.stderr)


class WindowCache:
    """ウィンドウの一覧を取り直すのは interval 秒に 1 回まで。"""

    def __init__(self, hypr: Hyprland, interval: float = 0.5) -> None:
        self.hypr = hypr
        self.interval = interval
        self._at = -math.inf
        self.monitors: list[Monitor] = []
        self.clients: list[Client] = []

    def refresh(self, now: float, force: bool = False) -> None:
        if not force and now - self._at < self.interval:
            return
        self._at = now
        self.monitors = self.hypr.monitors()
        self.clients = visible_clients(self.hypr.clients(), self.monitors)

    def active(self) -> Client | None:
        return next((c for c in self.clients if c.focus_history_id == 0), None)


def _gaze_json(g: GazePoint, f: Fixation | None) -> dict[str, Any]:
    d: dict[str, Any] = {
        "type": "gaze",
        "t": round(g.t, 4),
        "time": round(time.time(), 4),
        "x": round(g.x, 1),
        "y": round(g.y, 1),
        "raw_x": round(g.raw_x, 1),
        "raw_y": round(g.raw_y, 1),
        "fixation": f is not None,
    }
    if f is not None:
        d |= {
            "fix_x": round(f.x, 1),
            "fix_y": round(f.y, 1),
            "fix_duration": round(f.duration, 3),
        }
    return d


class Outputs:
    def __init__(self, opts: Options) -> None:
        self.streams: list[IO[str]] = []
        if opts.print_:
            self.streams.append(sys.stdout)
        self._record: IO[str] | None = None
        if opts.record:
            opts.record.parent.mkdir(parents=True, exist_ok=True)
            self._record = opts.record.open("a")
            self.streams.append(self._record)

    def write(self, d: dict[str, Any]) -> None:
        line = json.dumps(d, ensure_ascii=False) + "\n"
        for s in self.streams:
            s.write(line)
            s.flush()

    def close(self) -> None:
        if self._record:
            self._record.close()


def run(
    camera: Camera,
    tracker: FaceTracker,
    model: GazeModel,
    hypr: Hyprland | None,
    opts: Options,
) -> int:
    if (opts.cursor or opts.focus) and hypr is None:
        print("error: --cursor/--focus need Hyprland", file=sys.stderr)
        return 1
    windows = WindowCache(hypr) if hypr else None
    if windows:
        windows.refresh(time.monotonic(), force=True)
    monitors = windows.monitors if windows else []
    estimator = GazeEstimator(model, monitors, opts.filter)
    fixations = FixationDetector(opts.fixation_radius, opts.fixation_min_duration)
    out = Outputs(opts)
    out.write({"type": "monitors", "monitors": [m.to_json() for m in monitors]})
    paused = Paused()
    last_cursor: tuple[float, float] | None = None
    last_focus_start: float | None = None
    last_face = time.monotonic()

    try:
        while True:
            t, frame = camera.read()
            obs = tracker.process(t, frame)
            if obs is None:
                if t - last_face > opts.face_lost_reset:
                    estimator.reset()
                    fixations.reset()
                continue
            last_face = t
            g = estimator.update(obs)
            if g is None:  # まばたき: 注視は途切れさせない
                continue
            f = fixations.update(g.t, g.x, g.y)
            out.write(_gaze_json(g, f))
            if paused.value or hypr is None:
                continue

            try:
                if opts.cursor == "continuous" or (
                    opts.cursor == "fixation" and f is not None
                ):
                    x, y = (f.x, f.y) if f is not None else (g.x, g.y)
                    if (
                        last_cursor is None
                        or math.dist(last_cursor, (x, y)) >= opts.cursor_min_move
                    ):
                        hypr.move_cursor(x, y)
                        last_cursor = (x, y)

                if (
                    opts.focus
                    and windows is not None
                    and f is not None
                    and f.duration >= opts.focus_dwell
                    and f.start != last_focus_start
                ):
                    # 1 回の注視につき切り替えは 1 回まで
                    last_focus_start = f.start
                    windows.refresh(t)
                    target = client_at(windows.clients, f.x, f.y)
                    active = windows.active()
                    if target and (active is None or target.address != active.address):
                        hypr.focus_window(target.address)
                        windows.refresh(t, force=True)
                        print(f"focus: {target.title}", file=sys.stderr)
            except HyprlandError as e:
                print(f"warning: {e}", file=sys.stderr)
    except KeyboardInterrupt:
        return 0
    finally:
        out.close()
