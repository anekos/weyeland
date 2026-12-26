"""目の開け閉めのデータを集めて、目が閉じているかの分類器を学習する。

画面の指示に従って、両目を開ける、左目を閉じる、右目を閉じる、両目を閉じる、を
順番を変えながら何回か繰り返してもらう。その間、目で追うための点を画面の中で動かし続け、
視線の向きが変わってもまぶたの写り方を学べるようにする。
"""

import math
import random
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from weyeland.calibrate import (
    DIM,
    FG,
    WARN,
    Aborted,
    Display,
    _face_status,
    _frames,
    _restore_focus,
    select_monitors,
)
from weyeland.camera import Camera
from weyeland.eyes import EyeModel, EyeReport, ModelEyes, eye_vector, fit
from weyeland.hyprland import Hyprland, HyprlandError
from weyeland.tracker import FaceTracker, Observation

PROMPTS = {
    "open": "両目を開けたまま、ピピッと鳴るまで (8 秒)、全部のモニタをゆっくり見回してください",
    "left": "左目 (自分から見て左) を閉じて、点を目で追ってください",
    "right": "右目 (自分から見て右) を閉じて、点を目で追ってください",
    "both": "両目を閉じて、ピピッと鳴ったら開けてください",
}


LABELS = {"open": "両目開け", "left": "左目", "right": "右目", "both": "両目閉じ"}


@dataclass
class Params:
    rounds: int = 4
    omit: tuple[str, ...] = ()
    """記録しない動作 ("left", "right", "both")。できないとわかっているもの"""
    prepare: float = 2.0
    """Space を押してから記録を始めるまで [秒]"""
    record: float = 2.0
    """記録する時間 [秒]"""
    skip: float = 0.3
    """記録の最初の、目を閉じきっていないかもしれない時間 [秒]"""
    both_record: float = 1.6
    """両目を閉じる段は画面が見えないので短くする [秒]。終わりは音で知らせる"""
    open_record: float = 8.0
    """両目を開ける段は、ほかのモニタも見回すので長くする [秒]。

    見上げたり見下ろしたりするとまぶたの形と頭の向きが変わるので、それも「開いている」として
    学習させないと、カメラから離れたモニタを見たときに閉じていると誤判定する。
    """


@dataclass
class Segment:
    label: str
    vectors: list[np.ndarray]
    started: bool = False
    """記録を始めた (始まりの音を鳴らした) か"""


def _dot_position(t: float) -> tuple[float, float]:
    # 画面の中をゆっくり大きく動かす (リサジュー図形)
    return 0.5 + 0.4 * math.sin(0.9 * t), 0.5 + 0.38 * math.sin(1.3 * t + 0.6)


def _wait_start(d: Display, frames: Iterator[Observation | None]) -> None:
    pg = d.pg
    lines = [
        "目の開け閉めのキャリブレーション",
        "両目を開ける、片目を閉じる、両目を閉じる、を指示に従ってやってください",
        "いつもどおりに座って、頭もいつもの位置にしてください",
        "できない側のウインクは、やってみるだけで構いません (自動で使わないことになります)",
    ]
    while True:
        obs = next(frames)
        keys = d.poll()
        if pg.K_SPACE in keys or pg.K_RETURN in keys:
            return
        d.clear()
        d.block(
            [(s, FG, k > 0) for k, s in enumerate(lines)]
            + [("Space: 開始    Esc: 中止", DIM, True)],
            0.5,
        )
        _face_status(d, obs)
        d.flip()


RATE = 44100


def _tone(freq: float, seconds: float) -> np.ndarray:
    t = np.arange(int(RATE * seconds)) / RATE
    # 端でぷつっと鳴らないよう、始まりと終わりを短く絞る
    fade = np.minimum(1.0, np.minimum(t, seconds - t) / 0.01)
    return 0.4 * np.sin(2 * np.pi * freq * t) * fade


def _silence(seconds: float) -> np.ndarray:
    return np.zeros(int(RATE * seconds))


SOUNDS = {
    # 始まり: 低い音を 1 つ (ポッ)
    "start": lambda: _tone(523.0, 0.18),
    # 終わり: 高い音を 2 つ (ピピッ)。目を閉じていても始まりと聞き分けられるように
    "end": lambda: np.concatenate(
        [_tone(1318.0, 0.08), _silence(0.06), _tone(1318.0, 0.08)]
    ),
}


class Beeper:
    """記録の始まりと終わりを音で知らせる。音が出せなければ何もしない。"""

    def __init__(self, pygame: Any) -> None:
        self._sounds: dict[str, Any] = {}
        try:
            pygame.mixer.init(frequency=RATE, size=-16, channels=1)
            for name, make in SOUNDS.items():
                wave = (make() * 32767).astype(np.int16)
                self._sounds[name] = pygame.mixer.Sound(buffer=wave.tobytes())
        except pygame.error as e:  # 音の出ない環境でも続ける
            print(f"warning: sound disabled: {e}", file=sys.stderr)

    def play(self, name: str) -> None:
        if name in self._sounds:
            self._sounds[name].play()


def _step(
    d: Display,
    frames: Iterator[Observation | None],
    beeper: Beeper,
    label: str,
    p: Params,
    clock: float,
    progress: str,
) -> tuple[Segment, float]:
    """指示を出して Space を待ち、数えてから記録する。"""
    pg = d.pg
    record = {"both": p.both_record, "open": p.open_record}.get(label, p.record)
    seg = Segment(label, [])
    start: float | None = None
    """Space を押した時刻"""
    last = time.monotonic()
    while True:
        obs = next(frames)
        keys = d.poll()
        now = time.monotonic()
        # 点は Space を待つ間も動かし続ける
        clock += now - last
        last = now
        if start is None and (pg.K_SPACE in keys or pg.K_RETURN in keys):
            start = now
        elapsed = -1.0 if start is None else now - start
        if elapsed >= p.prepare + record:
            beeper.play("end")
            break
        d.clear()
        if label != "open":
            d.dot(*d.frac_to_px(*_dot_position(clock)), 10)
        if start is None:
            items = [
                (f"次: {PROMPTS[label]}", WARN, False),
                ("読んだら Space を押してください (2 秒後に始まります)", DIM, True),
            ]
        elif elapsed < p.prepare:
            items = [
                (PROMPTS[label], WARN, False),
                (f"{math.ceil(p.prepare - elapsed)}", FG, False),
            ]
        else:
            if not seg.started:
                seg.started = True
                beeper.play("start")
            items = [(PROMPTS[label], FG, False), ("記録中", DIM, True)]
            if elapsed >= p.prepare + p.skip and obs is not None:
                seg.vectors.append(eye_vector(obs))
        d.block(items, 0.15)
        d.text(progress, 0.5, 0.97, DIM, small=True)
        _face_status(d, obs)
        d.flip()
    return seg, clock


def _trim_both(segments: list[Segment]) -> None:
    """両目を閉じる段は画面が見えず、早めに開けてしまうことがある。開いていそうな点を除く。"""
    opened = [v for s in segments if s.label == "open" for v in s.vectors]
    if not opened:
        return
    # まぶたの開き (ランドマーク) の左右の平均
    ref = float(np.median([(v[0] + v[1]) / 2 for v in opened]))
    for s in segments:
        if s.label == "both":
            s.vectors = [v for v in s.vectors if (v[0] + v[1]) / 2 < 0.7 * ref]


def _show_result(
    d: Display,
    frames: Iterator[Observation | None],
    model: EyeModel,
) -> None:
    """結果と、学習した分類器での判定をその場で見せる。"""
    pg = d.pg
    eyes = ModelEyes(model)
    report = model.report
    assert report is not None
    acc = "   ".join(
        f"{LABELS[c]} 飛ばした"
        if c not in report.accuracy
        else f"{LABELS[c]} {report.accuracy[c] * 100:.0f}%"
        + (" (使わない)" if c in report.disabled else "")
        for c in ("open", "left", "right", "both")
    )
    while True:
        obs = next(frames)
        keys = d.poll()
        if pg.K_SPACE in keys or pg.K_RETURN in keys:
            return
        d.clear()
        items = [
            ("目の開け閉めのキャリブレーションが終わりました", FG, False),
            (acc, FG, True),
        ]
        if obs is not None:
            lc, rc = eyes.update(obs)
            state = {False: "開", True: "閉"}
            items.append((f"左目 {state[lc]}    右目 {state[rc]}", WARN, False))
        items.append(("ウインクやまばたきを試せます。Space / Esc: 終了", DIM, True))
        d.block(items, 0.45)
        _face_status(d, obs)
        d.flip()


def run(
    camera: Camera,
    tracker: FaceTracker,
    hypr: Hyprland | None,
    model_path: Path,
    monitor_name: str | None,
    params: Params,
) -> int:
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
        _wait_start(d, frames)
        beeper = Beeper(d.pg)
        labels = [c for c in ("open", "left", "right", "both") if c not in params.omit]
        steps = []
        for _ in range(params.rounds):
            random.shuffle(labels)
            steps += labels
        segments: list[Segment] = []
        clock = 0.0
        for n, label in enumerate(steps, 1):
            seg, clock = _step(
                d, frames, beeper, label, params, clock, f"{n} / {len(steps)}"
            )
            segments.append(seg)
        _trim_both(segments)
        x, ls, gs = [], [], []
        for k, seg in enumerate(segments):
            for v in seg.vectors:
                x.append(v)
                ls.append(seg.label)
                gs.append(k)
        if not x:
            print("error: no samples collected (face not detected?)", file=sys.stderr)
            return 1
        model = fit(np.array(x), ls, gs)
        report = model.report
        assert report is not None
        print(_summary(report), file=sys.stderr)
        if model.classes == ["open"]:
            # 保存すると目を閉じたことが一度も判定されなくなるので、決め打ちの判定のままにする
            print(
                "error: could not tell closed eyes from open ones; not saved",
                file=sys.stderr,
            )
            return 1
        model.save(model_path)
        print(f"saved eye model to {model_path}", file=sys.stderr)
        _show_result(d, frames, model)
        return 0
    except Aborted:
        print("aborted", file=sys.stderr)
        return 130
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except HyprlandError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        d.close()
        _restore_focus(hypr, prev_focus)


def _summary(report: EyeReport) -> str:
    acc = ", ".join(f"{c} {v * 100:.0f}%" for c, v in report.accuracy.items())
    s = f"accuracy (cv): {acc}; {report.n_samples} samples"
    if report.disabled:
        s += f"; disabled: {', '.join(report.disabled)}"
    return s
