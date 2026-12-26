"""視線推定のループ。カーソル操作、フォーカス切替、座標の出力と記録をする。

出力 (stdout と記録ファイル) は JSON Lines。
1 行目が {"type": "monitors", ...} で、そのあとに {"type": "gaze", ...} が続く。
SIGUSR1 でカーソル操作とフォーカス切替を一時停止・再開する
(例: hyprland.conf に `bind = SUPER, G, exec, pkill -USR1 -f weyeland`)。
"""

import json
import math
import os
import signal
import subprocess
import sys
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from weyeland.camera import Camera
from weyeland.config import Action, Bind, Config
from weyeland.eyes import EyeModel, make_eyes
from weyeland.filters import Fixation, FixationDetector
from weyeland.gaze import FilterParams, GazeEstimator, GazePoint
from weyeland.gesture import Gesture, GestureDetector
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
    focus_dwell: float = 0.5
    """同じウィンドウをこの秒数見ていたらフォーカスを移す"""
    focus_ratio: float = 0.8
    """focus_dwell 秒のうち、この割合以上の点が同じウィンドウにあればよい"""
    cursor_min_move: float = 40.0
    """移動量がこの論理ピクセル数より小さければカーソルを動かさない"""
    fixation_radius: float = 80.0
    fixation_min_duration: float = 0.15
    print_: bool = False
    record: Path | None = None
    filter: FilterParams | None = None
    face_lost_reset: float = 0.5
    """顔をこの秒数見失ったら、フィルタをリセットする"""
    config: Config | None = None
    """ジェスチャの設定。None ならジェスチャは検出して出力するだけ"""
    eye_model: EyeModel | None = None
    """calibrate-eyes で学習した、目が閉じているかの分類器"""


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


class WindowDwell:
    """直近 dwell 秒の視線の点の ratio 以上が同じウィンドウにあれば、そのウィンドウを返す。

    注視 (fixation) で判定すると、Web カメラの視線の揺れで 1 点はみ出しただけで計測が
    やり直しになり、dwell よりずっと長くかかる。ウィンドウは大きいので、点がどのウィンドウに
    入っているかで数えれば、揺れてもほぼ dwell 秒で決まる。
    """

    def __init__(self, dwell: float, ratio: float = 0.8) -> None:
        self.dwell = dwell
        self.ratio = ratio
        self._history: deque[tuple[float, str | None]] = deque()

    def update(self, t: float, address: str | None) -> str | None:
        self._history.append((t, address))
        # dwell 秒ぶんを覆う最小の履歴を残す
        while len(self._history) > 1 and t - self._history[1][0] >= self.dwell:
            self._history.popleft()
        if t - self._history[0][0] < self.dwell:
            return None
        counts = Counter(a for _, a in self._history)
        best, n = counts.most_common(1)[0]
        if best is None or n < self.ratio * len(self._history):
            return None
        return best

    def reset(self) -> None:
        self._history.clear()


def focus_step(
    hypr: Hyprland,
    windows: WindowCache,
    dwell: WindowDwell,
    t: float,
    x: float,
    y: float,
) -> Client | None:
    """視線の点を 1 つ数え、見続けていたウィンドウにフォーカスを移す。移したらそれを返す。"""
    windows.refresh(t)
    here = client_at(windows.clients, x, y, windows.monitors)
    address = dwell.update(t, here.address if here else None)
    # 履歴にあるウィンドウは、一覧を取り直したあとでは閉じたり special が
    # 閉じたりして見えなくなっていることがある。今の視線の下にあるものに限る
    if here is None or address != here.address:
        return None
    active = windows.active()
    if active is not None and here.address == active.address:
        return None
    # 失敗しても毎フレーム送り直さないよう、履歴を捨てて数え直す
    dwell.reset()
    # 一覧は最大 interval 秒古い。表示されていない special のウィンドウにフォーカスすると、
    # Hyprland はその special をフォーカス中のモニタで開いてしまうので、送る直前に確かめ直す
    windows.refresh(t, force=True)
    fresh = client_at(windows.clients, x, y, windows.monitors)
    if fresh is None or fresh.address != here.address:
        return None
    hypr.focus_window(here.address)
    windows.refresh(t, force=True)
    return here


class GazeHistory:
    """直近の視線の点。ジェスチャの位置には、目を閉じ始める前の点を使う。"""

    def __init__(self, keep: float = 5.0) -> None:
        self.keep = keep
        self._points: deque[GazePoint] = deque()

    def add(self, g: GazePoint) -> None:
        self._points.append(g)
        while g.t - self._points[0].t > self.keep:
            self._points.popleft()

    def before(self, t: float) -> GazePoint | None:
        return next((g for g in reversed(self._points) if g.t < t), None)

    def clear(self) -> None:
        self._points.clear()


def _env(prefix: str, c: Client | None) -> dict[str, str]:
    if c is None:
        return {}
    return {
        f"{prefix}_ADDRESS": c.address,
        f"{prefix}_CLASS": c.class_,
        f"{prefix}_TITLE": c.title,
    }


class GestureHandler:
    """ジェスチャに合う bind を探して実行する。"""

    def __init__(
        self, config: Config, hypr: Hyprland | None, windows: WindowCache | None
    ) -> None:
        self.config = config
        self.hypr = hypr
        self.windows = windows
        self._children: list[subprocess.Popen[bytes]] = []

    def handle(self, gesture: Gesture, gaze: GazePoint | None) -> Bind | None:
        active = gazed = None
        if self.windows is not None:
            self.windows.refresh(gesture.end, force=True)
            active = self.windows.active()
            if gaze is not None:
                gazed = client_at(
                    self.windows.clients, gaze.x, gaze.y, self.windows.monitors
                )
        bind = self.config.find(gesture.kind, active)
        if bind is None:
            return None
        if (
            bind.action == Action.FOCUS
            and gazed is not None
            and self.hypr
            and (active is None or gazed.address != active.address)
        ):
            self.hypr.focus_window(gazed.address)
        if bind.action == Action.CURSOR and gaze is not None and self.hypr:
            self.hypr.move_cursor(gaze.x, gaze.y)
        if bind.exec:
            self._exec(bind.exec, gesture, gaze, active, gazed)
        return bind

    def _exec(
        self,
        command: str,
        gesture: Gesture,
        gaze: GazePoint | None,
        active: Client | None,
        gazed: Client | None,
    ) -> None:
        env = dict(os.environ)
        env["WEYELAND_GESTURE"] = gesture.kind.value
        if gaze is not None:
            env["WEYELAND_X"] = str(round(gaze.x))
            env["WEYELAND_Y"] = str(round(gaze.y))
        env |= _env("WEYELAND_ACTIVE", active)
        env |= _env("WEYELAND_GAZE", gazed)
        # 終わった子プロセスを回収する
        self._children = [c for c in self._children if c.poll() is None]
        self._children.append(
            subprocess.Popen(["sh", "-c", command], env=env, start_new_session=True)
        )


def _gesture_json(gesture: Gesture, gaze: GazePoint | None) -> dict[str, Any]:
    d: dict[str, Any] = {
        "type": "gesture",
        "gesture": gesture.kind.value,
        "start": round(gesture.start, 4),
        "end": round(gesture.end, 4),
        "time": round(time.time(), 4),
    }
    if gaze is not None:
        d |= {"x": round(gaze.x, 1), "y": round(gaze.y, 1)}
    return d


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
    dwell = WindowDwell(opts.focus_dwell, opts.focus_ratio)
    gesture_params = opts.config.gestures if opts.config else None
    gestures = GestureDetector(gesture_params)
    eyes = make_eyes(gesture_params, opts.eye_model)
    history = GazeHistory()
    handler = (
        GestureHandler(opts.config, hypr, windows)
        if opts.config and opts.config.binds
        else None
    )
    last_face = time.monotonic()

    try:
        while True:
            t, frame = camera.read()
            obs = tracker.process(t, frame)
            if obs is None:
                if t - last_face > opts.face_lost_reset:
                    estimator.reset()
                    fixations.reset()
                    dwell.reset()
                    gestures.reset()
                    eyes.reset()
                    history.clear()
                continue
            last_face = t

            closed = eyes.update(obs)
            gesture = gestures.update(t, *closed)
            if gesture is not None:
                at = history.before(gesture.start)
                out.write(_gesture_json(gesture, at))
                if handler is not None and not paused.value:
                    try:
                        bind = handler.handle(gesture, at)
                    except HyprlandError as e:
                        print(f"warning: {e}", file=sys.stderr)
                    else:
                        what = bind.describe() if bind else "no bind"
                        print(
                            f"gesture: {gesture.kind.value} -> {what}", file=sys.stderr
                        )
            if all(closed):
                # 両目を閉じている間は、視線を推定できない。片目だけのときは使う
                # (見上げたときなどに片目を閉じていると誤判定して、視線が途切れないように。
                # 本当のウインクで少しずれても、フォーカスの判定は 8 割で足りる)
                continue

            g = estimator.update(obs)
            if g is None:  # まばたき: 注視は途切れさせない
                continue
            history.add(g)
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

                if opts.focus and windows is not None:
                    focused = focus_step(hypr, windows, dwell, t, g.x, g.y)
                    if focused:
                        print(f"focus: {focused.title}", file=sys.stderr)
            except HyprlandError as e:
                print(f"warning: {e}", file=sys.stderr)
    except KeyboardInterrupt:
        return 0
    finally:
        out.close()
