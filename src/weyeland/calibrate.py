"""全画面にターゲットを出して視線のサンプルを集め、モデルを学習する。

ウィンドウがグローバル座標のどこにあるかは Hyprland に問い合わせる。
ターゲットはウィンドウ内の割合で置き、Hyprland が報告する論理座標の矩形に写すので、
ネイティブ Wayland でも XWayland でも、スケーリングがあっても座標がずれない。
"""

import math
import os
import random
import sys
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from weyeland import samples as samples_mod
from weyeland.camera import Camera
from weyeland.gaze import FilterParams, GazeEstimator
from weyeland.hyprland import Client, Hyprland, HyprlandError, Monitor, Rect
from weyeland.model import FitReport, GazeModel
from weyeland.samples import Sample
from weyeland.tracker import FaceTracker, Observation

WINDOW_TITLE = "weyeland-calibrate"

BG = (20, 20, 24)
FG = (225, 225, 225)
DIM = (120, 120, 130)
TARGET = (255, 90, 60)
GAZE = (80, 200, 255)
WARN = (255, 190, 0)


class Aborted(Exception):
    pass


@dataclass(frozen=True)
class Params:
    grid: int = 3
    margin: float = 0.06
    move: float = 0.6
    """次のターゲットへ点が移動する時間 [秒]"""
    dwell: float = 1.6
    """ターゲットが止まっている時間 [秒]"""
    settle: float = 0.5
    """止まってから、サンプルを取り始めるまでの時間 [秒] (目がターゲットに追いつくのを待つ)"""
    min_samples: int = 8


def grid_targets(n: int, margin: float) -> list[tuple[float, float]]:
    """ウィンドウ内の割合 (0〜1) で表したターゲットの位置。"""
    if n < 2:
        raise ValueError("grid must be >= 2")
    vals = [margin + (1 - 2 * margin) * i / (n - 1) for i in range(n)]
    return [(x, y) for y in vals for x in vals]


def _close(a: Rect, b: Rect, tol: float = 2.0) -> bool:
    return all(
        abs(p - q) <= tol
        for p, q in ((a.x, b.x), (a.y, b.y), (a.width, b.width), (a.height, b.height))
    )


class Display:
    """キャリブレーション用のウィンドウ。

    Hyprland があれば、普通のウィンドウとして開いてから dispatcher で目的のモニタへ送り、
    全画面にする。SDL の全画面に任せると、どのモニタに出るかを選べないため。
    """

    def __init__(self, hypr: Hyprland | None) -> None:
        if os.environ.get("WAYLAND_DISPLAY"):
            os.environ.setdefault("SDL_VIDEODRIVER", "wayland,x11")
        import pygame

        self.pg = pygame
        self.hypr = hypr
        pygame.init()
        pygame.display.set_caption(WINDOW_TITLE)
        if hypr is None:
            self.surface = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        else:
            self.surface = pygame.display.set_mode((960, 540), pygame.RESIZABLE)
        pygame.mouse.set_visible(False)
        self.font = pygame.font.Font(None, 36)
        self.small = pygame.font.Font(None, 26)
        w, h = self.surface.get_size()
        self.rect = Rect(0, 0, w, h)
        self._message = ""
        if hypr is None:
            print("warning: no Hyprland; assuming window at (0, 0)", file=sys.stderr)

    def _own(self) -> Client | None:
        assert self.hypr is not None
        pid = os.getpid()
        try:
            return next((c for c in self.hypr.clients() if c.pid == pid), None)
        except HyprlandError:
            return None

    def _wait(self, message: str, done: Callable[[], bool], timeout: float) -> bool:
        """画面を描き続けながら、done() が真になるまで待つ。"""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.poll()
            self.clear()
            self.text(message, 0.5, 0.5)
            self.flip()
            if done():
                return True
            time.sleep(0.05)
        return False

    def _pump(self) -> None:
        """Hyprland の確認を待つあいだも、ウィンドウを描いてイベントを処理する。"""
        self.poll()
        self.clear()
        self.text(self._message, 0.5, 0.5)
        self.flip()

    def place_on(self, monitor: Monitor) -> None:
        """このウィンドウを monitor に送って全画面にする。"""
        hypr = self.hypr
        assert hypr is not None
        message = f"moving to {monitor.name}..."
        self._message = message
        own: list[Client] = []

        def found() -> bool:
            c = self._own()
            own[:] = [c] if c else []
            return c is not None

        if not self._wait(message, found, 4.0):
            raise HyprlandError("own window not found in Hyprland clients")
        c = own[0]
        hypr.pump = self._pump
        try:
            if c.fullscreen:
                hypr.set_fullscreen(c.address, False)
            if c.workspace != monitor.active_workspace:
                hypr.move_to_workspace_silent(c.address, monitor.active_workspace)
            hypr.focus_window(c.address)
            hypr.set_fullscreen(c.address, True)
        finally:
            hypr.pump = None

        stable: list[Rect] = []

        def settled() -> bool:
            c = self._own()
            if c is None:
                return False
            # Hyprland 側の矩形がモニタと一致し、pygame の surface の大きさも落ち着くまで待つ
            stable.append(c.rect)
            del stable[:-3]
            return (
                len(stable) == 3
                and len(set(stable)) == 1
                and _close(c.rect, monitor.rect)
            )

        if self._wait(message, settled, 4.0):
            self.rect = monitor.rect
        else:
            self.rect = stable[-1] if stable else monitor.rect
            print(
                f"warning: window did not become fullscreen on {monitor.name};"
                f" using {self.rect}",
                file=sys.stderr,
            )

    def poll(self) -> list[int]:
        """押されたキーを返す。Esc やウィンドウを閉じたら Aborted。"""
        pg = self.pg
        keys = []
        for ev in pg.event.get():
            if ev.type == pg.QUIT:
                raise Aborted
            if ev.type == pg.KEYDOWN:
                if ev.key in (pg.K_ESCAPE, pg.K_q):
                    raise Aborted
                keys.append(ev.key)
        self.surface = pg.display.get_surface()
        return keys

    def size(self) -> tuple[int, int]:
        w, h = self.surface.get_size()
        return w, h

    def frac_to_px(self, fx: float, fy: float) -> tuple[int, int]:
        w, h = self.size()
        return round(fx * w), round(fy * h)

    def frac_to_global(self, fx: float, fy: float) -> tuple[float, float]:
        r = self.rect
        return r.x + fx * r.width, r.y + fy * r.height

    def global_to_px(self, gx: float, gy: float) -> tuple[int, int]:
        r = self.rect
        return self.frac_to_px((gx - r.x) / r.width, (gy - r.y) / r.height)

    def clear(self) -> None:
        self.surface.fill(BG)

    def flip(self) -> None:
        self.pg.display.flip()

    def text(
        self,
        s: str,
        fx: float,
        fy: float,
        color: tuple[int, int, int] = FG,
        small: bool = False,
    ) -> None:
        img = (self.small if small else self.font).render(s, True, color)
        x, y = self.frac_to_px(fx, fy)
        self.surface.blit(img, img.get_rect(center=(x, y)))

    def dot(
        self, x: int, y: int, radius: float, color: tuple[int, int, int] = TARGET
    ) -> None:
        self.pg.draw.circle(self.surface, color, (x, y), max(1, round(radius)))

    def ring(self, x: int, y: int, radius: float, color: tuple[int, int, int]) -> None:
        self.pg.draw.circle(self.surface, color, (x, y), max(2, round(radius)), 2)

    def close(self) -> None:
        self.pg.display.quit()
        self.pg.quit()


def _frames(camera: Camera, tracker: FaceTracker) -> Iterator[Observation | None]:
    while True:
        t, frame = camera.read()
        yield tracker.process(t, frame)


def _face_status(d: Display, obs: Observation | None) -> None:
    if obs is None:
        d.text("face not detected", 0.5, 0.04, WARN, small=True)


def _wait_start(d: Display, frames: Iterator[Observation | None], message: str) -> None:
    pg = d.pg
    while True:
        obs = next(frames)
        keys = d.poll()
        if pg.K_SPACE in keys or pg.K_RETURN in keys:
            return
        d.clear()
        d.text(message, 0.5, 0.42)
        d.text("Keep your head still and follow the red dot with your eyes.", 0.5, 0.5)
        d.text("Space: start    Esc: abort", 0.5, 0.58, DIM, small=True)
        _face_status(d, obs)
        d.flip()


def _collect(
    d: Display,
    frames: Iterator[Observation | None],
    p: Params,
    session: str,
) -> list[Sample]:
    targets = grid_targets(p.grid, p.margin)
    order = list(range(len(targets)))
    random.shuffle(order)
    collected: list[Sample] = []
    prev = (0.5, 0.5)
    for n, i in enumerate(order, 1):
        fx, fy = targets[i]
        gx, gy = d.frac_to_global(fx, fy)
        got: list[Sample] = []
        start = time.monotonic()
        while True:
            obs = next(frames)
            d.poll()
            elapsed = time.monotonic() - start
            if elapsed >= p.move + p.dwell:
                break
            d.clear()
            if elapsed < p.move:
                # なめらかに移動させて、目が自然に追えるようにする
                k = 0.5 - 0.5 * math.cos(math.pi * elapsed / p.move)
                cx = prev[0] + (fx - prev[0]) * k
                cy = prev[1] + (fy - prev[1]) * k
                d.dot(*d.frac_to_px(cx, cy), 12)
            else:
                still = elapsed - p.move
                x, y = d.frac_to_px(fx, fy)
                d.ring(x, y, 12 + 28 * (1 - still / p.dwell), DIM)
                d.dot(x, y, 10)
                d.dot(x, y, 2, BG)
                if still >= p.settle and obs is not None:
                    got.append(Sample(session, i, (gx, gy), obs.features))
            d.text(f"{n} / {len(order)}", 0.5, 0.97, DIM, small=True)
            _face_status(d, obs)
            d.flip()
        prev = (fx, fy)
        if len(got) < p.min_samples:
            print(
                f"warning: target {i} got only {len(got)} samples; skipped",
                file=sys.stderr,
            )
            continue
        collected.extend(got)
    return collected


def _show_result(
    d: Display,
    frames: Iterator[Observation | None],
    estimator: GazeEstimator,
    summary: str,
) -> None:
    trail: list[tuple[int, int]] = []
    while True:
        obs = next(frames)
        keys = d.poll()
        if d.pg.K_SPACE in keys or d.pg.K_RETURN in keys:
            return
        d.clear()
        # 位置の目安になるように、ターゲットの格子を薄く描く
        for fx, fy in grid_targets(3, 0.06):
            d.ring(*d.frac_to_px(fx, fy), 6, DIM)
        if obs is not None and (g := estimator.update(obs)) is not None:
            trail = (trail + [d.global_to_px(g.x, g.y)])[-20:]
        for k, (x, y) in enumerate(trail):
            d.dot(x, y, 2 + 10 * (k + 1) / len(trail), GAZE)
        d.text(summary, 0.5, 0.45)
        d.text("Look around to check.  Space/Esc: finish", 0.5, 0.52, DIM, small=True)
        _face_status(d, obs)
        d.flip()


def select_monitors(
    monitors: list[Monitor], names: list[str], all_monitors: bool
) -> list[Monitor]:
    """キャリブレーションするモニタ。既定はフォーカスしているモニタ。"""
    if all_monitors:
        return sorted(monitors, key=lambda m: (m.rect.y, m.rect.x))
    if names:
        by_name = {m.name: m for m in monitors}
        unknown = [n for n in names if n not in by_name]
        if unknown:
            known = ", ".join(by_name)
            raise ValueError(f"unknown monitor: {', '.join(unknown)} (known: {known})")
        return [by_name[n] for n in names]
    focused = [m for m in monitors if m.focused]
    return focused[:1] or monitors[:1]


def run(
    camera: Camera,
    tracker: FaceTracker,
    hypr: Hyprland | None,
    samples_path: Path,
    model_path: Path,
    params: Params,
    reset: bool,
    monitor_names: list[str] | None = None,
    all_monitors: bool = False,
) -> int:
    monitors = hypr.monitors() if hypr else []
    try:
        targets: list[Monitor | None] = (
            list(select_monitors(monitors, monitor_names or [], all_monitors))
            if hypr
            else [None]
        )
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if reset and samples_path.exists():
        samples_path.unlink()
    previous = samples_mod.load(samples_path)
    prev_focus = hypr.active_window() if hypr else None
    d = Display(hypr)
    frames = _frames(camera, tracker)
    try:
        base = uuid.uuid4().hex[:8]
        new: list[Sample] = []
        for k, monitor in enumerate(targets, 1):
            if monitor is not None:
                d.place_on(monitor)
            name = monitor.name if monitor else "screen"
            print(f"calibrating {name} on {d.rect}", file=sys.stderr)
            message = f"Calibration: {name}"
            if len(targets) > 1:
                message += f" ({k}/{len(targets)})"
            if previous:
                message += f"  [+{len(previous)} existing samples]"
            _wait_start(d, frames, message)
            new += _collect(d, frames, params, f"{base}-{name}")
        if not new:
            print("error: no samples collected", file=sys.stderr)
            return 1
        samples_mod.append(samples_path, new)
        model, report = samples_mod.fit(previous + new)
        model.save(model_path)
        summary = summary_text(report)
        print(f"{summary}, alpha={report.alpha}", file=sys.stderr)
        print(f"saved model to {model_path}", file=sys.stderr)
        estimator = GazeEstimator(model, monitors, FilterParams())
        _show_result(d, frames, estimator, summary)
        return 0
    except Aborted:
        print("aborted", file=sys.stderr)
        return 130
    except HyprlandError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        d.close()
        _restore_focus(hypr, prev_focus)


def summary_text(report: FitReport) -> str:
    return (
        f"error ~{report.cv_error:.0f}px (cv)  /  {report.n_targets} targets,"
        f" {report.n_samples} samples"
    )


def _restore_focus(hypr: Hyprland | None, prev: Client | None) -> None:
    if hypr and prev:
        try:
            hypr.focus_window(prev.address)
        except HyprlandError:
            pass


def check(
    camera: Camera,
    tracker: FaceTracker,
    hypr: Hyprland | None,
    model: GazeModel,
    monitor_name: str | None,
) -> int:
    """キャリブレーションはせずに、保存済みのモデルで最後の確認画面だけを出す。"""
    monitors = hypr.monitors() if hypr else []
    try:
        target = (
            select_monitors(monitors, [monitor_name] if monitor_name else [], False)[0]
            if hypr
            else None
        )
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    prev_focus = hypr.active_window() if hypr else None
    d = Display(hypr)
    frames = _frames(camera, tracker)
    try:
        if target is not None:
            d.place_on(target)
        summary = summary_text(model.report) if model.report else "check"
        estimator = GazeEstimator(model, monitors, FilterParams())
        _show_result(d, frames, estimator, summary)
        return 0
    except Aborted:
        return 0
    except HyprlandError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        d.close()
        _restore_focus(hypr, prev_focus)


def refit(samples_path: Path, model_path: Path) -> int:
    """保存済みのサンプルからモデルだけを学習し直す。"""
    all_samples = samples_mod.load(samples_path)
    if not all_samples:
        print(f"error: no samples in {samples_path}", file=sys.stderr)
        return 1
    model, report = samples_mod.fit(all_samples)
    model.save(model_path)
    print(
        f"cv error {report.cv_error:.1f}px, train error {report.train_error:.1f}px,"
        f" {report.n_targets} targets, {report.n_samples} samples,"
        f" alpha={report.alpha}",
        file=sys.stderr,
    )
    return 0
