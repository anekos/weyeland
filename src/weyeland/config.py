"""設定ファイル (TOML)。ジェスチャごとに、フォーカス中のウィンドウに応じた動作を決める。

例:

    [gestures]
    long_blink = 0.4

    [[bind]]
    gesture = "long_blink"
    class = "^firefox$"
    title = "YouTube"
    exec = "ydotool key 57:1 57:0"

    [[bind]]
    gesture = "long_blink"
    action = "focus"

bind は上から順に見て、最初に合ったものだけを実行する。
"""

import re
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from weyeland.gesture import GestureKind, GestureParams
from weyeland.hyprland import Client


class ConfigError(Exception):
    pass


class Action:
    FOCUS = "focus"
    """見ているウィンドウにフォーカスを移す"""
    CURSOR = "cursor"
    """見ている位置にカーソルを動かす"""
    ALL = (FOCUS, CURSOR)


@dataclass(frozen=True)
class Bind:
    gesture: GestureKind
    class_: re.Pattern[str] | None = None
    """フォーカス中のウィンドウの class に search で合う正規表現"""
    title: re.Pattern[str] | None = None
    action: str | None = None
    exec: str | None = None
    """sh -c で実行するコマンド。WEYELAND_* の環境変数で視線の位置などを渡す"""

    def matches(self, gesture: GestureKind, active: Client | None) -> bool:
        if gesture != self.gesture:
            return False
        if self.class_ is not None and not (
            active and self.class_.search(active.class_)
        ):
            return False
        return self.title is None or bool(active and self.title.search(active.title))

    def describe(self) -> str:
        parts = [self.gesture.value]
        if self.class_ is not None:
            parts.append(f"class={self.class_.pattern!r}")
        if self.title is not None:
            parts.append(f"title={self.title.pattern!r}")
        if self.action:
            parts.append(f"action={self.action}")
        if self.exec:
            parts.append(f"exec={self.exec!r}")
        return " ".join(parts)


@dataclass(frozen=True)
class Config:
    gestures: GestureParams = field(default_factory=GestureParams)
    binds: tuple[Bind, ...] = ()

    def find(self, gesture: GestureKind, active: Client | None) -> Bind | None:
        return next((b for b in self.binds if b.matches(gesture, active)), None)


def _regex(where: str, value: Any) -> re.Pattern[str] | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ConfigError(f"{where}: must be a string")
    try:
        return re.compile(value)
    except re.error as e:
        raise ConfigError(f"{where}: invalid regex {value!r}: {e}") from e


def _bind(i: int, d: Any) -> Bind:
    where = f"bind[{i}]"
    if not isinstance(d, dict):
        raise ConfigError(f"{where}: must be a table")
    unknown = set(d) - {"gesture", "class", "title", "action", "exec"}
    if unknown:
        raise ConfigError(f"{where}: unknown keys: {', '.join(sorted(unknown))}")
    names = ", ".join(k.value for k in GestureKind)
    try:
        gesture = GestureKind(str(d.get("gesture")))
    except ValueError:
        raise ConfigError(
            f"{where}.gesture: must be one of {names} (got {d.get('gesture')!r})"
        ) from None
    action = d.get("action")
    if action is not None and action not in Action.ALL:
        raise ConfigError(
            f"{where}.action: must be one of {', '.join(Action.ALL)} (got {action!r})"
        )
    exec_ = d.get("exec")
    if exec_ is not None and not isinstance(exec_, str):
        raise ConfigError(f"{where}.exec: must be a string")
    if action is None and exec_ is None:
        raise ConfigError(f"{where}: needs action or exec")
    return Bind(
        gesture=gesture,
        class_=_regex(f"{where}.class", d.get("class")),
        title=_regex(f"{where}.title", d.get("title")),
        action=action,
        exec=exec_,
    )


def _gestures(d: Any) -> GestureParams:
    if not isinstance(d, dict):
        raise ConfigError("gestures: must be a table")
    known = {f.name for f in fields(GestureParams)}
    unknown = set(d) - known
    if unknown:
        raise ConfigError(
            f"gestures: unknown keys: {', '.join(sorted(unknown))}"
            f" (known: {', '.join(sorted(known))})"
        )
    for k, v in d.items():
        if not isinstance(v, int | float) or isinstance(v, bool):
            raise ConfigError(f"gestures.{k}: must be a number")
    return GestureParams(**{k: float(v) for k, v in d.items()})


def parse(d: dict[str, Any]) -> Config:
    unknown = set(d) - {"gestures", "bind"}
    if unknown:
        raise ConfigError(f"unknown keys: {', '.join(sorted(unknown))}")
    binds = d.get("bind", [])
    if not isinstance(binds, list):
        raise ConfigError("bind: must be an array of tables ([[bind]])")
    return Config(
        gestures=_gestures(d.get("gestures", {})),
        binds=tuple(_bind(i, b) for i, b in enumerate(binds)),
    )


def load(path: Path) -> Config:
    try:
        with path.open("rb") as f:
            d = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from e
    try:
        return parse(d)
    except ConfigError as e:
        raise ConfigError(f"{path}: {e}") from e
