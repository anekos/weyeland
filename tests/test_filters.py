import pytest

from weyeland.filters import FixationDetector, OneEuroFilter


def test_one_euro_converges_and_smooths():
    f = OneEuroFilter(min_cutoff=1.0, beta=0.0)
    assert f(0.0, 0.0) == 0.0
    first = f(1 / 30, 100.0)
    assert 0 < first < 100
    v = first
    for i in range(2, 200):
        v = f(i / 30, 100.0)
    assert v == pytest.approx(100.0, abs=0.01)


def test_one_euro_reset():
    f = OneEuroFilter()
    f(0.0, 0.0)
    f.reset()
    assert f(1.0, 50.0) == 50.0


def test_fixation_detected_after_min_duration():
    d = FixationDetector(radius=10, min_duration=0.2)
    assert d.update(0.0, 100, 100) is None
    assert d.update(0.1, 102, 100) is None
    fix = d.update(0.25, 101, 101)
    assert fix is not None
    assert fix.start == 0.0
    assert fix.x == pytest.approx(101, abs=1)


def test_fixation_broken_by_saccade():
    d = FixationDetector(radius=10, min_duration=0.2)
    for i in range(10):
        d.update(i * 0.05, 100, 100)
    assert d.update(0.5, 500, 500) is None
    fix = d.update(0.75, 501, 500)
    assert fix is not None
    assert fix.start == 0.5


def test_long_fixation_keeps_start_beyond_window():
    d = FixationDetector(radius=10, min_duration=0.1, window=0.5)
    fix = None
    for i in range(100):
        fix = d.update(i * 0.05, 100, 100)
    assert fix is not None
    assert fix.start == 0.0
    assert fix.duration == pytest.approx(99 * 0.05)


def test_blink_detected_as_short_dip():
    from weyeland.filters import BlinkDetector

    b = BlinkDetector(ratio=0.6, window=1.5)
    for i in range(30):
        assert not b.update(i / 30, 0.25)
    assert b.update(1.0, 0.05)


def test_blink_reference_follows_lowered_eyelids():
    """下のモニタを見てまぶたが下がり続けても、しばらくすればまばたき扱いしない。"""
    from weyeland.filters import BlinkDetector

    b = BlinkDetector(ratio=0.6, window=1.5)
    t = 0.0
    for _ in range(45):
        b.update(t, 0.25)
        t += 1 / 30
    results = []
    for _ in range(90):
        results.append(b.update(t, 0.12))
        t += 1 / 30
    assert results[0]  # 下がった直後はまばたきに見える
    assert not any(results[-30:])  # 基準が追いついたあとは違う
