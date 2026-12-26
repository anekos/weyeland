"""カメラ映像にランドマークと特徴量を重ねて表示する (デバッグ用)。

目の向きと頭の向きを、右下のパネルに点で示す。左右上下を見て点が同じ向きに動けば、
特徴量が視線の方向を捉えている。キー操作:

- c: 今の向きをパネルの中心にする
- m: 鏡像表示を切り替える
- q / Esc: 終了
"""

import os
import sys
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from weyeland import fonts
from weyeland.camera import Camera, Frame
from weyeland.eyes import EyeModel, make_eyes
from weyeland.features import EYE_IMAGE_LEFT, EYE_IMAGE_RIGHT, FEATURE_NAMES
from weyeland.gaze import GazeEstimator
from weyeland.gesture import GestureDetector, GestureParams
from weyeland.tracker import FaceTracker, Observation

ARROW_GAIN = 6.0
"""目の中心から虹彩へのずれを、矢印として何倍に伸ばして描くか"""

PANEL = 170
"""パネル 1 枚の大きさ [px]"""


@dataclass
class Indicator:
    """2 次元の値を、中心からのずれとして -1〜1 に写す。

    表示の幅は、これまでに出た最大のずれに合わせて広がり、ゆっくり縮む。
    """

    min_range: float
    decay: float = 0.998
    center: tuple[float, float] | None = None
    range_: list[float] = field(default_factory=lambda: [0.0, 0.0])

    def recenter(self, v: tuple[float, float]) -> None:
        self.center = v
        self.range_ = [0.0, 0.0]

    def to_unit(self, v: tuple[float, float]) -> tuple[float, float]:
        if self.center is None:
            self.recenter(v)
        assert self.center is not None
        out = []
        for i in range(2):
            d = v[i] - self.center[i]
            self.range_[i] = max(self.range_[i] * self.decay, abs(d), self.min_range)
            out.append(max(-1.0, min(1.0, d / self.range_[i])))
        return out[0], out[1]


def _eye_values(obs: Observation) -> tuple[float, float]:
    return float(obs.features[0]), float(obs.features[1])


def _head_values(obs: Observation) -> tuple[float, float]:
    names = FEATURE_NAMES
    return (
        float(obs.features[names.index("yaw")]),
        float(obs.features[names.index("pitch")]),
    )


def _draw_eyes(frame: Frame, obs: Observation) -> None:
    for idx in (EYE_IMAGE_LEFT, EYE_IMAGE_RIGHT):
        left, right, upper, lower, iris = (obs.points[i] for i in idx)
        for p in (left, right, upper, lower):
            cv2.circle(frame, (round(p[0]), round(p[1])), 2, (0, 255, 0), -1)
        cv2.circle(frame, (round(iris[0]), round(iris[1])), 3, (0, 0, 255), -1)
        origin = (left + right) / 2
        tip = origin + (iris - origin) * ARROW_GAIN
        cv2.arrowedLine(
            frame,
            (round(origin[0]), round(origin[1])),
            (round(tip[0]), round(tip[1])),
            (0, 255, 255),
            2,
            tipLength=0.3,
        )


def _draw_eye_state(
    pygame: Any, screen: Any, font: Any, closed: tuple[bool, bool]
) -> None:
    """目の開け閉めを、離れて見ても読めるように大きく、上の真ん中に出す。"""
    parts = [("左", closed[0]), ("右", closed[1])]
    imgs = [
        font.render(
            f" {side} {'閉' if c else '開'} ",
            True,
            (255, 255, 255),
            (200, 40, 40) if c else (30, 130, 60),
        )
        for side, c in parts
    ]
    gap = font.get_height() // 3
    total = sum(i.get_width() for i in imgs) + gap
    x = (screen.get_width() - total) // 2
    for img in imgs:
        screen.blit(img, (x, gap))
        x += img.get_width() + gap


def run(
    camera: Camera,
    tracker: FaceTracker,
    estimator: GazeEstimator | None,
    gesture_params: GestureParams | None = None,
    eye_model: EyeModel | None = None,
) -> int:
    if os.environ.get("WAYLAND_DISPLAY"):
        os.environ.setdefault("SDL_VIDEODRIVER", "wayland,x11")
    import pygame

    pygame.init()
    pygame.display.set_caption("weyeland-preview")
    w, h = camera.size
    # 4K のカメラでもウィンドウは大きくしすぎない
    k = min(1.0, 1280 / w)
    screen = pygame.display.set_mode((round(w * k), round(h * k)), pygame.RESIZABLE)
    font_cache: dict[int, Any] = {}

    def font_of(size: int) -> Any:
        if size not in font_cache:
            font_cache[size] = fonts.load(pygame, size)
        return font_cache[size]

    font = font_of(17)
    last_state: tuple[bool, bool] | None = None
    mirror = True
    eyes = Indicator(min_range=0.03)
    head = Indicator(min_range=0.15)
    trail: deque[tuple[float, float]] = deque(maxlen=15)
    gestures = GestureDetector(gesture_params)
    closed_eyes = make_eyes(gesture_params, eye_model)
    last_gesture: tuple[float, str] | None = None

    def panel(
        x0: int,
        y0: int,
        label: str,
        points: list[tuple[float, float]],
    ) -> None:
        rect = pygame.Rect(x0, y0, PANEL, PANEL)
        pygame.draw.rect(screen, (0, 0, 0), rect)
        pygame.draw.rect(screen, (120, 120, 120), rect, 1)
        cx, cy = rect.center
        pygame.draw.line(screen, (60, 60, 60), (x0, cy), (x0 + PANEL, cy))
        pygame.draw.line(screen, (60, 60, 60), (cx, y0), (cx, y0 + PANEL))
        r = PANEL / 2 - 8
        for k, (u, v) in enumerate(points):
            size = 2 + 6 * (k + 1) / len(points)
            pygame.draw.circle(
                screen, (80, 200, 255), (cx + u * r, cy + v * r), round(size)
            )
        screen.blit(font.render(label, True, (200, 200, 200)), (x0 + 6, y0 + 4))

    line_h = font.get_linesize()
    try:
        while True:
            recenter = False
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    return 0
                if ev.type == pygame.KEYDOWN:
                    if ev.key in (pygame.K_ESCAPE, pygame.K_q):
                        return 0
                    if ev.key == pygame.K_m:
                        mirror = not mirror
                    if ev.key == pygame.K_c:
                        recenter = True
            t, frame = camera.read()
            obs = tracker.process(t, frame)
            lines = []
            head_point: tuple[float, float] | None = None
            if obs is None:
                lines.append("顔が見つかりません")
            else:
                if recenter:
                    eyes.recenter(_eye_values(obs))
                    head.recenter(_head_values(obs))
                    trail.clear()
                _draw_eyes(frame, obs)
                # 鏡像表示では、本人が右を見たら点が右に動くよう x の符号を反転する
                sx = -1.0 if mirror else 1.0
                u, v = eyes.to_unit(_eye_values(obs))
                trail.append((sx * u, v))
                hu, hv = head.to_unit(_head_values(obs))
                head_point = (sx * hu, hv)
                for name, val in zip(FEATURE_NAMES, obs.features):
                    lines.append(f"{name:>9} {val:+.4f}")
                lc, rc = closed_eyes.update(obs)
                gesture = gestures.update(t, lc, rc)
                if gesture is not None:
                    last_gesture = (t, gesture.kind.value)
                state = {False: "開", True: "閉"}
                how = "学習済み" if eye_model else "しきい値"
                lines.append(f"目  左 {state[lc]}  右 {state[rc]}  ({how}で判定)")
                eye_state = (lc, rc)
                if eye_state != last_state:
                    print(f"目: 左 {state[lc]}  右 {state[rc]}", file=sys.stderr)
                    last_state = eye_state
                if last_gesture is not None and t - last_gesture[0] < 2.0:
                    lines.append(f"ジェスチャ {last_gesture[1]}")
                if estimator is not None:
                    g = estimator.update(obs)
                    lines.append(
                        "まばたき" if g is None else f"視線 {g.x:7.0f} {g.y:7.0f}"
                    )
            if mirror:
                frame = np.ascontiguousarray(cv2.flip(frame, 1))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            surf = pygame.image.frombuffer(
                np.ascontiguousarray(rgb).tobytes(), (rgb.shape[1], rgb.shape[0]), "RGB"
            )
            screen = pygame.display.get_surface() or screen
            sw, sh = screen.get_size()
            screen.blit(pygame.transform.smoothscale(surf, (sw, sh)), (0, 0))
            font = font_of(max(17, sh // 32))
            line_h = font.get_linesize()
            if obs is not None and last_state is not None:
                _draw_eye_state(pygame, screen, font_of(max(32, sh // 9)), last_state)
            for n, s in enumerate(lines):
                img = font.render(s, True, (255, 255, 0), (0, 0, 0))
                screen.blit(img, (8, 8 + n * line_h))
            help_text = f"c: 中心を合わせる   m: 左右反転 ({'オン' if mirror else 'オフ'})   q: 終了"
            screen.blit(
                font.render(help_text, True, (220, 220, 220), (0, 0, 0)),
                (8, sh - line_h - 6),
            )
            panel(sw - PANEL - 8, sh - PANEL - 8, "目", list(trail))
            panel(
                sw - 2 * PANEL - 16,
                sh - PANEL - 8,
                "顔の向き",
                [head_point] if head_point else [],
            )
            pygame.display.flip()
    finally:
        pygame.quit()
