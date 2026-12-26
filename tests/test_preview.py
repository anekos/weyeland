import pytest

from weyeland.preview import Indicator


def test_first_value_becomes_center():
    ind = Indicator(min_range=0.1)
    assert ind.to_unit((0.3, -0.2)) == (0.0, 0.0)
    assert ind.to_unit((0.35, -0.2)) == pytest.approx((0.5, 0.0))


def test_range_grows_with_deviation_and_clamps():
    ind = Indicator(min_range=0.1, decay=1.0)
    ind.recenter((0.0, 0.0))
    assert ind.to_unit((0.4, 0.0)) == pytest.approx((1.0, 0.0))
    # 幅が 0.4 に広がったので、0.2 は半分の位置になる
    assert ind.to_unit((0.2, -0.05)) == pytest.approx((0.5, -0.5))


def test_recenter():
    ind = Indicator(min_range=0.1)
    ind.to_unit((0.0, 0.0))
    ind.recenter((1.0, 1.0))
    assert ind.to_unit((1.0, 1.0)) == (0.0, 0.0)
