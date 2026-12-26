from weyeland.run import WindowDwell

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
