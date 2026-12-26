import json
import re
from pathlib import Path

import pytest

from weyeland.hyprland import Hyprland, HyprlandError

LUA_PARSE_ERROR = "[string \"return hl.dispatch(...\"]:1: error: ')' expected"


class FakeHyprland(Hyprland):
    """状態を持つ偽の Hyprland。works に入っている書き方だけが実際に効く。

    Lua モードでは、効かない Lua の書き方にも "ok" を返す (本物でそういう報告がある)。
    """

    def __init__(self, lua: bool, works: set[str]) -> None:
        super().__init__(Path("/nonexistent"))
        self.is_lua = lua
        self.works = works
        self.verify_timeout = 0.05
        self.sent: list[str] = []
        self.win = {"workspace": "9", "ws_id": 9, "fullscreen": 0}
        self.active = "0xother"
        self.cursor = (0, 0)

    def _client_json(self):
        return {
            "address": "0xabc",
            "at": [0, 0],
            "size": [1, 1],
            "pid": 1,
            "workspace": {"name": self.win["workspace"], "id": self.win["ws_id"]},
            "fullscreen": self.win["fullscreen"],
        }

    def request(self, command: str) -> str:
        if command.startswith("j/"):
            what = command[2:]
            if what == "clients":
                return json.dumps([self._client_json()])
            if what == "workspaces":
                return json.dumps([{"name": "top", "id": 7}, {"name": "9", "id": 9}])
            if what == "activewindow":
                return json.dumps({**self._client_json(), "address": self.active})
            if what == "cursorpos":
                return json.dumps({"x": self.cursor[0], "y": self.cursor[1]})
            raise AssertionError(command)
        self.sent.append(command)
        if "no_op" in command:
            return "ok" if self.is_lua else "Invalid dispatcher"
        is_lua_cmd = "hl." in command
        if self.is_lua != is_lua_cmd:
            return LUA_PARSE_ERROR if self.is_lua else "Invalid dispatcher"
        self._apply(command)
        return "ok"

    def _apply(self, c: str) -> None:
        w = self.works
        if m := re.search(r'workspace = "name:(\w+)"', c):
            if "lua_name" in w and "eval" not in c:
                self.win.update(workspace=m[1], ws_id=7)
        elif m := re.search(r'workspace = "(\w+)"', c):
            if "lua_bare" in w:
                self.win.update(workspace=m[1], ws_id=7)
        elif (m := re.search(r"movetoworkspacesilent name:(\w+)", c)) and "legacy" in w:
            self.win.update(workspace=m[1], ws_id=7)
        if ("hl.dsp.focus" in c or "focuswindow" in c) and "focus" in w:
            self.active = "0xabc"
        if 'action = "set"' in c and "lua_set" in w:
            self.win["fullscreen"] = 2
        if (
            c == "dispatch fullscreen 0"
            and "legacy_toggle" in w
            and self.active == "0xabc"
        ):
            self.win["fullscreen"] = 0 if self.win["fullscreen"] else 2
        pattern = r"cursor\.move\(\{ x = (\d+), y = (\d+) \}\)"
        if (m := re.search(pattern, c)) and "cursor" in w:
            self.cursor = (int(m[1]), int(m[2]))
        if (m := re.search(r"movecursor (\d+) (\d+)", c)) and "cursor" in w:
            self.cursor = (int(m[1]), int(m[2]))


def test_falls_back_when_ok_but_no_effect():
    """name: の形が "ok" を返しても効かなければ、次の書き方を試す。"""
    h = FakeHyprland(lua=True, works={"lua_bare"})
    h.move_to_workspace_silent("0xabc", "top")
    assert h.win["workspace"] == "top"
    assert h.chosen() == {"move_to_workspace": "lua_bare"}
    tried = [a for a in h.attempts if a.op == "move_to_workspace"]
    assert [a.verified for a in tried] == [False, True]
    assert tried[0].accepted

    # 2 回目は効いた書き方から試す
    h.sent.clear()
    h.move_to_workspace_silent("0xabc", "9")
    assert h.sent == [
        (
            'dispatch hl.dsp.window.move({ workspace = "9", window = "address:0xabc",'
            " follow = false })"
        )
    ]


def test_legacy_mode():
    h = FakeHyprland(lua=False, works={"legacy", "focus", "legacy_toggle", "cursor"})
    h.move_to_workspace_silent("0xabc", "top")
    h.focus_window("0xabc")
    h.set_fullscreen("0xabc", True)
    h.move_cursor(10.4, 20.6)
    assert h.win == {"workspace": "top", "ws_id": 7, "fullscreen": 2}
    assert h.cursor == (10, 21)
    assert h.chosen() == {
        "move_to_workspace": "legacy",
        "focus_window": "legacy",
        "set_fullscreen": "legacy_toggle_active",
        "move_cursor": "legacy",
    }


def test_toggle_not_sent_when_already_in_state():
    h = FakeHyprland(lua=False, works={"legacy_toggle", "focus"})
    h.win["fullscreen"] = 2
    h.set_fullscreen("0xabc", True)
    assert h.sent == ["dispatch hl.dsp.no_op()"]


def test_nothing_works_raises_with_tried_commands():
    h = FakeHyprland(lua=True, works=set())
    with pytest.raises(HyprlandError) as e:
        h.move_to_workspace_silent("0xabc", "top")
    msg = str(e.value)
    assert "no command took effect" in msg
    assert 'workspace = "name:top"' in msg
    assert "workspace = 7" in msg  # j/workspaces の id も試す


def test_cursor_not_verified_after_chosen():
    h = FakeHyprland(lua=True, works={"cursor"})
    h.move_cursor(5, 6)
    n = len(h.attempts)
    h.move_cursor(7, 8)
    assert h.cursor == (7, 8)
    assert len(h.attempts) == n


def test_forced_mode(monkeypatch):
    monkeypatch.setenv("WEYELAND_HYPRLAND_DISPATCH", "legacy")
    h = FakeHyprland(lua=True, works=set())
    assert not h.lua
    assert h.sent == []
    monkeypatch.setenv("WEYELAND_HYPRLAND_DISPATCH", "bogus")
    with pytest.raises(HyprlandError):
        FakeHyprland(lua=True, works=set())


def test_lua_detected_from_lua_error():
    class NoNoOp(FakeHyprland):
        def request(self, command: str) -> str:
            return LUA_PARSE_ERROR

    assert NoNoOp(lua=True, works=set()).lua


def test_lua_string_escape():
    h = FakeHyprland(lua=True, works=set())
    with pytest.raises(HyprlandError):
        h.move_to_workspace_silent("0xabc", 'we"ird')
    assert any(r'workspace = "name:we\"ird"' in c for c in h.sent)


class SpecialHyprland(Hyprland):
    """special の引っ越しを再現する偽の Hyprland (Lua モード)。

    本物と同じく、フォーカス中のモニタ以外に出ている special のウィンドウにフォーカスすると、
    special がフォーカス中のモニタへ移る。
    """

    def __init__(self) -> None:
        super().__init__(Path("/nonexistent"))
        self.verify_timeout = 0.05
        self.focused_monitor = "B"
        self.special_on = "A"
        self.active = "0xregular"
        self.sent: list[str] = []

    def _monitor(self, name: str, x: int):
        return {
            "name": name,
            "x": x,
            "y": 0,
            "width": 1000,
            "height": 1000,
            "scale": 1.0,
            "transform": 0,
            "focused": self.focused_monitor == name,
            "activeWorkspace": {"id": 1 if name == "A" else 2, "name": name.lower()},
            "specialWorkspace": {
                "name": "special:term" if self.special_on == name else ""
            },
        }

    def _client(self, address: str, ws: str):
        return {
            "address": address,
            "at": [0, 0],
            "size": [1, 1],
            "pid": 1,
            "workspace": {"name": ws},
        }

    def request(self, command: str) -> str:
        if command.startswith("j/"):
            what = command[2:]
            if what == "monitors":
                return json.dumps([self._monitor("A", 0), self._monitor("B", 1000)])
            if what == "clients":
                return json.dumps(
                    [
                        self._client("0xspecial", "special:term"),
                        self._client("0xregular", "b"),
                    ]
                )
            if what == "activewindow":
                return json.dumps(self._client(self.active, "x"))
            raise AssertionError(command)
        self.sent.append(command)
        if "no_op" in command:
            return "ok"
        if m := re.search(r'monitor = "(\w+)"', command):
            self.focused_monitor = m[1]
        elif 'window = "address:0xspecial"' in command:
            if self.special_on != self.focused_monitor:
                self.special_on = self.focused_monitor  # 引っ越してしまう
            self.active = "0xspecial"
        return "ok"


def test_focus_special_on_other_monitor_keeps_it_in_place():
    h = SpecialHyprland()
    h.focus_window("0xspecial")
    assert h.active == "0xspecial"
    assert h.special_on == "A"
    assert h.focused_monitor == "A"
    assert h.sent[1:] == [
        'dispatch hl.dsp.focus({ monitor = "A" })',
        'dispatch hl.dsp.focus({ window = "address:0xspecial" })',
    ]


def test_focus_special_on_focused_monitor_skips_monitor_focus():
    h = SpecialHyprland()
    h.focused_monitor = "A"
    h.focus_window("0xspecial")
    assert h.special_on == "A"
    assert not any("monitor =" in c for c in h.sent)
