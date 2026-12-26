from weyeland.hyprland import Client, Monitor
from weyeland.run import WindowCache, WindowDwell, focus_step

FPS = 30


def _feed(dwell: WindowDwell, addresses: list[str | None]) -> list[str | None]:
    return [dwell.update(i / FPS, a) for i, a in enumerate(addresses)]


def test_decides_after_dwell() -> None:
    results = _feed(WindowDwell(0.5), ["a"] * 30)
    first = next(i for i, r in enumerate(results) if r == "a")
    assert first == 15  # 0.5 秒ちょうど


def test_tolerates_jitter_outside_window() -> None:
    # 5 点に 1 点は別のウィンドウにはみ出しても、ほぼ dwell 秒で決まる
    addresses: list[str | None] = ["b" if i % 5 == 4 else "a" for i in range(30)]
    results = _feed(WindowDwell(0.5), addresses)
    first = next(i for i, r in enumerate(results) if r == "a")
    assert first <= 16


def test_undecided_when_split() -> None:
    addresses: list[str | None] = ["a", "b"] * 30
    assert all(r is None for r in _feed(WindowDwell(0.5), addresses))


def test_no_window_is_not_a_target() -> None:
    assert all(r is None for r in _feed(WindowDwell(0.5), [None] * 30))


def test_reset_restarts_count() -> None:
    dwell = WindowDwell(0.5)
    results = _feed(dwell, ["a"] * 20)
    assert results[-1] == "a"
    dwell.reset()
    assert dwell.update(20 / FPS, "a") is None


class _FakeHypr:
    def __init__(self, clients: list[Client]) -> None:
        self.clients_json = clients
        self.focused: list[str] = []

    def monitors(self) -> list[Monitor]:
        return [Monitor.from_json(MONITOR)]

    def clients(self) -> list[Client]:
        return list(self.clients_json)

    def focus_window(self, address: str) -> None:
        self.focused.append(address)


MONITOR = {
    "name": "DP-1",
    "x": 0,
    "y": 0,
    "width": 2000,
    "height": 1000,
    "scale": 1.0,
    "transform": 0,
    "focused": True,
    "activeWorkspace": {"id": 1, "name": "1"},
    "specialWorkspace": {"name": ""},
}


def _win(addr: str, x: int, fh: int) -> Client:
    return Client.from_json(
        {
            "address": addr,
            "at": [x, 0],
            "size": [1000, 1000],
            "workspace": {"name": "1"},
            "floating": False,
            "focusHistoryID": fh,
            "mapped": True,
            "hidden": False,
            "pid": 1,
            "title": addr,
        }
    )


def _setup(clients: list[Client]) -> tuple[_FakeHypr, WindowCache, WindowDwell]:
    hypr = _FakeHypr(clients)
    windows = WindowCache(hypr, interval=0.0)  # type: ignore[arg-type]
    return hypr, windows, WindowDwell(0.5)


def test_focus_step_focuses_window_looked_at() -> None:
    hypr, windows, dwell = _setup([_win("0xa", 0, 0), _win("0xb", 1000, 1)])
    for i in range(30):
        focus_step(hypr, windows, dwell, i / FPS, 1500, 500)  # type: ignore[arg-type]
    assert hypr.focused == ["0xb"]


def test_focus_step_window_vanished_from_history() -> None:
    # 0xb を見続けている間に 0xb が消えた (閉じた、special が閉じた) 。落ちずに何もしない
    hypr, windows, dwell = _setup([_win("0xa", 0, 0), _win("0xb", 1000, 1)])
    for i in range(14):
        focus_step(hypr, windows, dwell, i / FPS, 1500, 500)  # type: ignore[arg-type]
    hypr.clients_json = [_win("0xa", 0, 0)]
    for i in range(14, 30):
        focus_step(hypr, windows, dwell, i / FPS, 1500, 500)  # type: ignore[arg-type]
    assert hypr.focused == []


def _special_win(addr: str) -> Client:
    return Client.from_json(
        {
            "address": addr,
            "at": [1000, 0],
            "size": [1000, 1000],
            "workspace": {"name": "special:term"},
            "floating": False,
            "focusHistoryID": 3,
            "mapped": True,
            "hidden": False,
            "pid": 1,
            "title": addr,
        }
    )


class _SpecialHypr(_FakeHypr):
    def __init__(self, clients: list[Client]) -> None:
        super().__init__(clients)
        self.special = "special:term"

    def monitors(self) -> list[Monitor]:
        return [
            Monitor.from_json({**MONITOR, "specialWorkspace": {"name": self.special}})
        ]


def test_focus_step_rechecks_special_before_focusing() -> None:
    # special を出している間に見始め、フォーカスする直前に special が閉じられた
    hypr = _SpecialHypr([_win("0xa", 0, 0), _special_win("0xs")])
    windows = WindowCache(hypr, interval=10.0)  # type: ignore[arg-type]
    dwell = WindowDwell(0.5)
    windows.refresh(0.0, force=True)
    for i in range(14):
        focus_step(hypr, windows, dwell, i / FPS, 1500, 500)  # type: ignore[arg-type]
    hypr.special = ""  # 一覧のキャッシュはまだ古いまま
    for i in range(14, 30):
        focus_step(hypr, windows, dwell, i / FPS, 1500, 500)  # type: ignore[arg-type]
    assert hypr.focused == []


def test_focus_step_focuses_visible_special() -> None:
    hypr = _SpecialHypr([_win("0xa", 0, 0), _special_win("0xs")])
    windows = WindowCache(hypr, interval=10.0)  # type: ignore[arg-type]
    dwell = WindowDwell(0.5)
    for i in range(30):
        focus_step(hypr, windows, dwell, i / FPS, 1500, 500)  # type: ignore[arg-type]
    assert hypr.focused == ["0xs"]


def _app(addr: str, x: int, fh: int, cls: str) -> Client:
    c = _win(addr, x, fh)
    return Client(**{**c.__dict__, "class_": cls})


def test_gesture_runs_bind_for_focused_window(tmp_path) -> None:
    import time as time_

    from weyeland.config import parse
    from weyeland.gaze import GazePoint
    from weyeland.gesture import Gesture, GestureKind
    from weyeland.run import GestureHandler

    out = tmp_path / "env.txt"
    config = parse(
        {
            "bind": [
                {
                    "gesture": "long_blink",
                    "class": "^firefox$",
                    "exec": f'echo "$WEYELAND_GESTURE $WEYELAND_X $WEYELAND_Y'
                    f' $WEYELAND_ACTIVE_CLASS $WEYELAND_GAZE_ADDRESS" > {out}',
                },
                {"gesture": "long_blink", "action": "focus"},
            ]
        }
    )
    # 0xa (firefox) にフォーカスがあり、0xb を見ている
    hypr = _FakeHypr([_app("0xa", 0, 0, "firefox"), _app("0xb", 1000, 1, "kitty")])
    windows = WindowCache(hypr, interval=10.0)  # type: ignore[arg-type]
    handler = GestureHandler(config, hypr, windows)  # type: ignore[arg-type]
    gaze = GazePoint(t=0.9, x=1500, y=500, raw_x=1500, raw_y=500)
    bind = handler.handle(Gesture(GestureKind.LONG_BLINK, 1.0, 1.5), gaze)
    assert bind is config.binds[0]
    for _ in range(100):
        if out.exists() and out.read_text():
            break
        time_.sleep(0.02)
    assert out.read_text().split() == ["long_blink", "1500", "500", "firefox", "0xb"]
    assert hypr.focused == []

    # kitty にフォーカスがあれば 2 番目の bind (見ているウィンドウにフォーカス)
    hypr.clients_json = [_app("0xa", 0, 1, "firefox"), _app("0xb", 1000, 0, "kitty")]
    gaze = GazePoint(t=0.9, x=500, y=500, raw_x=500, raw_y=500)
    bind = handler.handle(Gesture(GestureKind.LONG_BLINK, 1.0, 1.5), gaze)
    assert bind is config.binds[1]
    assert hypr.focused == ["0xa"]


def test_gaze_history_before() -> None:
    from weyeland.gaze import GazePoint
    from weyeland.run import GazeHistory

    h = GazeHistory()
    for i in range(10):
        h.add(GazePoint(t=i * 0.1, x=i, y=i, raw_x=i, raw_y=i))
    p = h.before(0.45)
    assert p is not None and p.x == 4
    assert h.before(0.0) is None
