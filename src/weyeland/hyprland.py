"""Hyprland の IPC ソケット (.socket.sock) を直接使うクライアント。

座標はすべて Hyprland のグローバルな論理座標 (スケーリング適用後のレイアウト座標)。
"""

import json
import os
import socket
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class HyprlandError(RuntimeError):
    pass


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    width: float
    height: float

    def contains(self, x: float, y: float) -> bool:
        return self.x <= x < self.x + self.width and self.y <= y < self.y + self.height

    def clamp(self, x: float, y: float) -> tuple[float, float]:
        return (
            min(max(x, self.x), self.x + self.width - 1),
            min(max(y, self.y), self.y + self.height - 1),
        )

    def distance(self, x: float, y: float) -> float:
        cx, cy = self.clamp(x, y)
        return float(((cx - x) ** 2 + (cy - y) ** 2) ** 0.5)


@dataclass(frozen=True)
class Monitor:
    name: str
    rect: Rect
    active_workspace: str
    """ワークスペースの名前。名前つきのワークスペースには id がないことがあるので、名前で照合する"""
    special_workspace: str
    """表示中の special ワークスペースの名前。なければ空文字列"""
    focused: bool = False

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "Monitor":
        scale = float(d.get("scale", 1.0)) or 1.0
        width = d["width"] / scale
        height = d["height"] / scale
        if int(d.get("transform", 0)) % 2 == 1:  # 90°/270° 回転
            width, height = height, width
        return cls(
            name=d["name"],
            rect=Rect(float(d["x"]), float(d["y"]), width, height),
            active_workspace=str(d.get("activeWorkspace", {}).get("name", "")),
            special_workspace=str(d.get("specialWorkspace", {}).get("name", "")),
            focused=bool(d.get("focused", False)),
        )

    def to_json(self) -> dict[str, Any]:
        r = self.rect
        return {"name": self.name, "x": r.x, "y": r.y, "w": r.width, "h": r.height}


@dataclass(frozen=True)
class Client:
    address: str
    title: str
    pid: int
    rect: Rect
    workspace: str
    floating: bool
    mapped: bool
    hidden: bool
    focus_history_id: int
    fullscreen: int = 0
    """0: なし、1: 最大化、2: 全画面 (古い Hyprland では bool)"""
    workspace_id: int | None = None
    class_: str = ""
    """アプリの class (Wayland の app_id)"""
    initial_class: str = ""

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "Client":
        x, y = d["at"]
        w, h = d["size"]
        return cls(
            address=d["address"],
            title=d.get("title", ""),
            pid=int(d.get("pid", -1)),
            rect=Rect(float(x), float(y), float(w), float(h)),
            workspace=str(d.get("workspace", {}).get("name", "")),
            floating=bool(d.get("floating", False)),
            mapped=bool(d.get("mapped", True)),
            hidden=bool(d.get("hidden", False)),
            focus_history_id=int(d.get("focusHistoryID", 1 << 30)),
            fullscreen=int(d.get("fullscreen", 0)),
            workspace_id=_int_or_none(d.get("workspace", {}).get("id")),
            class_=str(d.get("class", "")),
            initial_class=str(d.get("initialClass", "")),
        )


def _int_or_none(v: Any) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def clamp_to_monitors(
    monitors: list[Monitor], x: float, y: float
) -> tuple[float, float]:
    """点がどのモニタの外にあれば、いちばん近いモニタの中に寄せる。"""
    if not monitors:
        return x, y
    nearest = min(monitors, key=lambda m: m.rect.distance(x, y))
    return nearest.rect.clamp(x, y)


def monitor_at(monitors: list[Monitor], x: float, y: float) -> Monitor | None:
    return next((m for m in monitors if m.rect.contains(x, y)), None)


def visible_clients(clients: list[Client], monitors: list[Monitor]) -> list[Client]:
    """いま操作の対象になるウィンドウ。

    special ワークスペースを出しているモニタでは、その下にある通常のワークスペースの
    ウィンドウは見えていても対象にしない。フォーカスすると special が閉じてしまう。
    """
    workspaces = {m.active_workspace for m in monitors if not m.special_workspace}
    workspaces |= {m.special_workspace for m in monitors if m.special_workspace}
    return [
        c for c in clients if c.mapped and not c.hidden and c.workspace in workspaces
    ]


def client_at(
    clients: list[Client],
    x: float,
    y: float,
    monitors: list[Monitor] | None = None,
) -> Client | None:
    """点の下にあるウィンドウ。

    重なっていたら、special ワークスペースのもの、フローティング、最近フォーカスしたもの
    の順に優先する。monitors を渡すと、special を出しているモニタでどのウィンドウにも
    当たらなかった点 (隙間や、視線の揺れではみ出した所) は、その special のいちばん近い
    ウィンドウにする。
    """
    hits = [c for c in clients if c.rect.contains(x, y)]
    if hits:
        return min(
            hits,
            key=lambda c: (
                not c.workspace.startswith("special:"),
                not c.floating,
                c.focus_history_id,
            ),
        )
    m = monitor_at(monitors or [], x, y)
    if m is None or not m.special_workspace:
        return None
    special = [c for c in clients if c.workspace == m.special_workspace]
    return min(special, key=lambda c: c.rect.distance(x, y), default=None)


def socket_path() -> Path:
    sig = os.environ.get("HYPRLAND_INSTANCE_SIGNATURE")
    if not sig:
        raise HyprlandError("HYPRLAND_INSTANCE_SIGNATURE is not set (not in Hyprland?)")
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    candidates = []
    if runtime:
        candidates.append(Path(runtime) / "hypr" / sig / ".socket.sock")
    candidates.append(Path("/tmp/hypr") / sig / ".socket.sock")
    for p in candidates:
        if p.exists():
            return p
    raise HyprlandError(f"Hyprland socket not found: {candidates}")


def lua_str(s: str) -> str:
    """Lua の文字列リテラルにする。"""
    escaped = s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{escaped}"'


DEBUG_ENV = "WEYELAND_DEBUG"
"""空でなければ、IPC のやりとりを stderr に出す"""

DISPATCH_ENV = "WEYELAND_HYPRLAND_DISPATCH"
"""dispatcher の書き方を強制する環境変数 (lua または legacy)"""


def _requests(commands: str | list[str]) -> list[str]:
    return [commands] if isinstance(commands, str) else commands


@dataclass
class Attempt:
    op: str
    command: str
    reply: str
    accepted: bool
    """返事がエラーでなかった"""
    verified: bool
    """実際に効いたことを確かめられた"""


Check = Callable[[], bool]
Candidate = tuple[str, str | list[str]]
"""(書き方の名前, 生の要求。複数なら順に送る)"""


class Hyprland:
    """Hyprland の IPC クライアント。

    dispatcher の書き方は Hyprland のバージョンや設定 (Lua か hyprlang か) で変わり、
    しかも効かない書き方でも "ok" が返ることがある。そこで命令ごとに書き方の候補を
    順に送り、`j/clients` などで本当に効いたかを確かめる。効いた書き方は覚えておき、
    次からはそれを最初に試す。
    """

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or socket_path()
        forced = os.environ.get(DISPATCH_ENV, "").strip().lower()
        if forced not in ("", "lua", "legacy"):
            raise HyprlandError(f"{DISPATCH_ENV} must be lua or legacy: {forced}")
        self._lua: bool | None = None if not forced else forced == "lua"
        self.pump: Callable[[], None] | None = None
        """確認を待つあいだに呼ぶ関数。自分のウィンドウのイベント処理を止めないために使う"""
        self.attempts: list[Attempt] = []
        self._chosen: dict[str, str] = {}
        """op ごとの、効いた書き方の名前"""
        self.verify_timeout = 1.0

    def request(self, command: str) -> str:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(2.0)
            s.connect(str(self.path))
            s.sendall(command.encode())
            chunks = []
            while chunk := s.recv(65536):
                chunks.append(chunk)
        reply = b"".join(chunks).decode(errors="replace")
        if os.environ.get(DEBUG_ENV):
            # j/clients は長いので、返事は先頭だけにする
            short = reply if len(reply) <= 300 else reply[:300] + "..."
            print(f"ipc> {command}\nipc< {short}", file=sys.stderr)
        return reply

    def json(self, command: str) -> Any:
        return json.loads(self.request(f"j/{command}"))

    @property
    def lua(self) -> bool:
        """Lua の書き方を先に試すか。"""
        if self._lua is None:
            reply = self.request("dispatch hl.dsp.no_op()").strip()
            # Lua モードなら成功するか、少なくとも Lua のエラーが返る
            self._lua = (
                reply == "ok" or "hl.dispatch" in reply or "lua" in reply.lower()
            )
        return self._lua

    def _wait_for(self, check: Check, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while True:
            if self.pump:
                self.pump()
            try:
                if check():
                    return True
            except HyprlandError:
                pass
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)

    def _try(
        self,
        op: str,
        lua: list[Candidate],
        legacy: list[Candidate],
        check: Check,
        verify_always: bool = True,
    ) -> None:
        """候補 (名前, 生の要求) を順に送り、check() が真になったら終わる。"""
        candidates = list(lua + legacy if self.lua else legacy + lua)
        chosen = self._chosen.get(op)
        if chosen is not None:
            if not verify_always:
                for command in _requests(dict(candidates)[chosen]):
                    self.request(command)
                return
            candidates.sort(key=lambda c: c[0] != chosen)
        for name, commands in candidates:
            # トグルの命令もあるので、すでに望みの状態なら送らない
            if self._wait_for(check, 0):
                return
            command = " ; ".join(_requests(commands))
            accepted = True
            replies = []
            for c in _requests(commands):
                reply = self.request(c).strip()
                replies.append(reply)
                low = reply.lower()
                if "error" in low or "invalid" in low or "unknown" in low:
                    accepted = False
                    break
            reply = " ; ".join(replies)
            verified = accepted and self._wait_for(check, self.verify_timeout)
            self.attempts.append(Attempt(op, command, reply, accepted, verified))
            if verified:
                self._chosen[op] = name
                return
        tried = "\n".join(
            f"  {a.command}\n    -> {a.reply or '(empty)'}"
            for a in self.attempts
            if a.op == op
        )
        raise HyprlandError(f"{op}: no command took effect. tried:\n{tried}")

    def chosen(self) -> dict[str, str]:
        return dict(self._chosen)

    def monitors(self) -> list[Monitor]:
        return [Monitor.from_json(d) for d in self.json("monitors")]

    def clients(self) -> list[Client]:
        return [Client.from_json(d) for d in self.json("clients")]

    def client(self, address: str) -> Client | None:
        return next((c for c in self.clients() if c.address == address), None)

    def active_window(self) -> Client | None:
        d = self.json("activewindow")
        return Client.from_json(d) if d and "address" in d else None

    def workspace_ids(self) -> dict[str, int]:
        out = {}
        for d in self.json("workspaces"):
            i = _int_or_none(d.get("id"))
            if i is not None and "name" in d:
                out[str(d["name"])] = i
        return out

    def cursor_pos(self) -> tuple[float, float]:
        d = self.json("cursorpos")
        return float(d["x"]), float(d["y"])

    def move_cursor(self, x: float, y: float) -> None:
        x_, y_ = round(x), round(y)

        def check() -> bool:
            cx, cy = self.cursor_pos()
            return abs(cx - x_) <= 2 and abs(cy - y_) <= 2

        # 毎フレーム呼ばれるので、効く書き方がわかったあとは確かめない
        self._try(
            "move_cursor",
            [
                ("lua", f"dispatch hl.dsp.cursor.move({{ x = {x_}, y = {y_} }})"),
                ("lua_positional", f"dispatch hl.dsp.cursor.move({{ {x_}, {y_} }})"),
            ],
            [("legacy", f"dispatch movecursor {x_} {y_}")],
            check,
            verify_always=False,
        )

    def focus_monitor(self, name: str) -> None:
        def check() -> bool:
            return any(m.name == name and m.focused for m in self.monitors())

        self._try(
            "focus_monitor",
            [("lua", f"dispatch hl.dsp.focus({{ monitor = {lua_str(name)} }})")],
            [("legacy", f"dispatch focusmonitor {name}")],
            check,
        )

    def focus_window(self, address: str) -> None:
        """ウィンドウにフォーカスを移す。

        Hyprland は、フォーカス中のモニタ以外で表示されている special ワークスペースの
        ウィンドウにフォーカスを移すと、その special をフォーカス中のモニタへ引っ越させる
        (Actions::focus が changeWorkspace を呼び、フォーカス中のモニタに setSpecialWorkspace
        する)。そうならないよう、先に special を出しているモニタへフォーカスを移しておく。
        """
        target = self.client(address)
        if target is not None and target.workspace.startswith("special:"):
            owner = next(
                (m for m in self.monitors() if m.special_workspace == target.workspace),
                None,
            )
            if owner is not None and not owner.focused:
                self.focus_monitor(owner.name)
        win = lua_str("address:" + address)

        def check() -> bool:
            a = self.active_window()
            return a is not None and a.address == address

        self._try(
            "focus_window",
            [
                ("lua", f"dispatch hl.dsp.focus({{ window = {win} }})"),
                (
                    "lua_eval_object",
                    (
                        f"eval local w = hl.get_window({win})"
                        " hl.dispatch(hl.dsp.focus({ window = w }))"
                    ),
                ),
            ],
            [("legacy", f"dispatch focuswindow address:{address}")],
            check,
        )

    def move_to_workspace_silent(self, address: str, workspace: str) -> None:
        win = lua_str("address:" + address)
        ws_id = self.workspace_ids().get(workspace)

        def check() -> bool:
            c = self.client(address)
            return c is not None and (
                c.workspace == workspace
                or (ws_id is not None and c.workspace_id == ws_id)
            )

        def move(ws: str) -> str:
            return (
                "dispatch hl.dsp.window.move({"
                f" workspace = {ws}, window = {win}, follow = false }})"
            )

        lua: list[Candidate] = [
            ("lua_name", move(lua_str("name:" + workspace))),
            ("lua_bare", move(lua_str(workspace))),
        ]
        if ws_id is not None:
            lua += [
                ("lua_id", move(str(ws_id))),
                ("lua_id_str", move(lua_str(str(ws_id)))),
            ]
        lua.append(
            (
                "lua_eval_object",
                (
                    f"eval local w = hl.get_window({win})"
                    " hl.dispatch(hl.dsp.window.move({ window = w,"
                    f" workspace = {lua_str('name:' + workspace)}, follow = false }}))"
                ),
            )
        )
        legacy: list[Candidate] = [
            (
                "legacy",
                f"dispatch movetoworkspacesilent name:{workspace},address:{address}",
            )
        ]
        if ws_id is not None:
            legacy.append(
                (
                    "legacy_id",
                    f"dispatch movetoworkspacesilent {ws_id},address:{address}",
                )
            )
        self._try("move_to_workspace", lua, legacy, check)

    def set_fullscreen(self, address: str, on: bool) -> None:
        """address のウィンドウを全画面にする (on=False なら解除する)。"""
        win = lua_str("address:" + address)
        action = "set" if on else "unset"
        state = 2 if on else 0

        def check() -> bool:
            c = self.client(address)
            return c is not None and bool(c.fullscreen) == on

        self._try(
            "set_fullscreen",
            [
                (
                    "lua_set",
                    (
                        "dispatch hl.dsp.window.fullscreen({"
                        f' mode = "fullscreen", action = "{action}", window = {win} }})'
                    ),
                ),
                (
                    "lua_state",
                    (
                        "dispatch hl.dsp.window.fullscreen_state({"
                        f" internal = {state}, client = {state}, window = {win} }})"
                    ),
                ),
                # アクティブなウィンドウのトグル。前もってフォーカスしておく
                (
                    "lua_toggle_active",
                    [
                        f"dispatch hl.dsp.focus({{ window = {win} }})",
                        'dispatch hl.dsp.window.fullscreen({ mode = "fullscreen" })',
                    ],
                ),
            ],
            [
                (
                    "legacy_toggle_active",
                    [
                        f"dispatch focuswindow address:{address}",
                        "dispatch fullscreen 0",
                    ],
                )
            ],
            check,
        )
