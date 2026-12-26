import pytest

from weyeland.calibrate import select_monitors
from weyeland.hyprland import (
    Client,
    Monitor,
    Rect,
    clamp_to_monitors,
    client_at,
    monitor_at,
    visible_clients,
)

# 3 枚の 4K: 上下に 2 枚、右に縦置き 1 枚。名前つきワークスペースには id がない
MONITORS_JSON = [
    {
        "name": "DP-2",
        "width": 3840,
        "height": 2160,
        "x": 3840,
        "y": 1080,
        "activeWorkspace": {"id": 9, "name": "9"},
        "specialWorkspace": {"name": ""},
        "scale": 1,
        "transform": 3,
        "focused": True,
    },
    {
        "name": "DP-3",
        "width": 3840,
        "height": 2160,
        "x": 0,
        "y": 2160,
        "activeWorkspace": {"id": 3, "name": "3"},
        "specialWorkspace": {"name": ""},
        "scale": 1,
        "transform": 0,
        "focused": False,
    },
    {
        "name": "HDMI-A-1",
        "width": 3840,
        "height": 2160,
        "x": 0,
        "y": 0,
        "activeWorkspace": {"address": "top", "type": "normal", "name": "top"},
        "specialWorkspace": {"address": "", "type": "", "name": ""},
        "scale": 1,
        "transform": 0,
        "focused": False,
    },
]


def _monitors():
    return [Monitor.from_json(d) for d in MONITORS_JSON]


def _client(addr, ws, x, y, w, h, floating=False, fh=5, **kw):
    return Client.from_json(
        {
            "address": addr,
            "at": [x, y],
            "size": [w, h],
            "workspace": {"name": ws},
            "floating": floating,
            "focusHistoryID": fh,
            "mapped": True,
            "hidden": False,
            "pid": 1,
            "title": addr,
            **kw,
        }
    )


def test_monitor_layout():
    dp2, dp3, hdmi = _monitors()
    assert dp2.rect == Rect(3840, 1080, 2160, 3840)  # 縦置き
    assert dp3.rect == Rect(0, 2160, 3840, 2160)
    assert hdmi.rect == Rect(0, 0, 3840, 2160)
    assert hdmi.active_workspace == "top"
    assert hdmi.special_workspace == ""
    assert dp2.focused and not dp3.focused


def test_scale():
    m = Monitor.from_json({**MONITORS_JSON[1], "scale": 2.0})
    assert m.rect == Rect(0, 2160, 1920, 1080)


def test_monitor_at_and_clamp():
    ms = _monitors()
    assert monitor_at(ms, 100, 100).name == "HDMI-A-1"
    assert monitor_at(ms, 100, 3000).name == "DP-3"
    assert monitor_at(ms, 5000, 4000).name == "DP-2"
    # DP-2 の上の空き地は、いちばん近い DP-2 の上端に寄せる
    assert monitor_at(ms, 5000, 500) is None
    assert clamp_to_monitors(ms, 5000, 500) == (5000, 1080)
    assert clamp_to_monitors(ms, -50, 500) == (0, 500)
    assert clamp_to_monitors([], 5, 6) == (5, 6)


def test_visible_clients_by_workspace_name():
    ms = _monitors()
    cs = [
        _client("0x1", "top", 0, 0, 100, 100),
        _client("0x2", "5", 0, 0, 100, 100),
        _client("0x3", "9", 3840, 1080, 100, 100),
        _client("0x4", "3", 0, 2160, 100, 100, hidden=True),
    ]
    assert [c.address for c in visible_clients(cs, ms)] == ["0x1", "0x3"]


def test_visible_special_workspace():
    ms = [
        Monitor.from_json(
            {**MONITORS_JSON[0], "specialWorkspace": {"name": "special:term"}}
        )
    ]
    cs = [_client("0x1", "special:term", 0, 0, 1, 1)]
    assert len(visible_clients(cs, ms)) == 1


def test_client_at_prefers_floating_then_recent():
    cs = [
        _client("0xtiled", "1", 0, 0, 1000, 1000, fh=0),
        _client("0xfloat_old", "1", 100, 100, 300, 300, floating=True, fh=4),
        _client("0xfloat_new", "1", 150, 150, 300, 300, floating=True, fh=2),
    ]
    assert client_at(cs, 50, 50).address == "0xtiled"
    assert client_at(cs, 120, 120).address == "0xfloat_old"
    assert client_at(cs, 200, 200).address == "0xfloat_new"
    assert client_at(cs, 5000, 5000) is None


def test_client_fullscreen_bool_or_int():
    assert _client("0x1", "1", 0, 0, 1, 1, fullscreen=True).fullscreen == 1
    assert _client("0x1", "1", 0, 0, 1, 1, fullscreen=2).fullscreen == 2
    assert _client("0x1", "1", 0, 0, 1, 1).fullscreen == 0


def test_select_monitors():
    ms = _monitors()
    assert [m.name for m in select_monitors(ms, [], False)] == ["DP-2"]
    assert [m.name for m in select_monitors(ms, [], True)] == [
        "HDMI-A-1",
        "DP-2",
        "DP-3",
    ]
    assert [m.name for m in select_monitors(ms, ["DP-3", "HDMI-A-1"], False)] == [
        "DP-3",
        "HDMI-A-1",
    ]
    with pytest.raises(ValueError, match="DP-9"):
        select_monitors(ms, ["DP-9"], False)


def _with_special(name="special:term"):
    ms = _monitors()
    ms[0] = Monitor.from_json({**MONITORS_JSON[0], "specialWorkspace": {"name": name}})
    return ms


def test_special_hides_regular_windows_beneath():
    # DP-2 (ワークスペース 9) の上に special を出している
    ms = _with_special()
    cs = [
        _client("0xregular", "9", 3840, 1080, 2160, 3840, fh=0),
        _client("0xspecial", "special:term", 4000, 1500, 1000, 1000, fh=3),
        _client("0xother", "top", 0, 0, 100, 100),
    ]
    visible = visible_clients(cs, ms)
    assert [c.address for c in visible] == ["0xspecial", "0xother"]
    assert client_at(visible, 4500, 2000, ms).address == "0xspecial"


def test_special_wins_over_floating_regular():
    cs = [
        _client("0xfloat", "9", 0, 0, 500, 500, floating=True, fh=0),
        _client("0xspecial", "special:term", 0, 0, 500, 500, fh=3),
    ]
    assert client_at(cs, 100, 100).address == "0xspecial"


def test_gap_on_special_monitor_picks_nearest_special():
    ms = _with_special()
    cs = [
        _client("0xnear", "special:term", 4000, 1500, 1000, 1000),
        _client("0xfar", "special:term", 4000, 4000, 1000, 1000),
    ]
    # どの special のウィンドウにも当たらないが、0xnear のすぐ右
    assert client_at(cs, 5100, 2000, ms).address == "0xnear"
    # monitors を渡さなければ、これまでどおり当たらない
    assert client_at(cs, 5100, 2000) is None


def test_gap_on_regular_monitor_is_nothing():
    ms = _with_special()
    cs = [_client("0xspecial", "special:term", 4000, 1500, 1000, 1000)]
    # HDMI-A-1 (0,0) には special は出ていない
    assert client_at(cs, 50, 50, ms) is None
