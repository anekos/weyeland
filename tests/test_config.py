from pathlib import Path

import pytest

from weyeland.config import CameraConfig, ConfigError, FocusConfig, load, parse
from weyeland.gesture import GestureKind
from weyeland.hyprland import Client


def _client(cls: str, title: str) -> Client:
    return Client.from_json(
        {"address": "0x1", "at": [0, 0], "size": [1, 1], "class": cls, "title": title}
    )


EXAMPLE = """
[gestures]
long_blink = 0.5

[[bind]]
gesture = "long_blink"
class = "^firefox$"
title = "YouTube"
exec = "ydotool key 57:1 57:0"

[[bind]]
gesture = "long_blink"
class = "^firefox$"
exec = "echo firefox"

[[bind]]
gesture = "long_blink"
action = "focus"
"""


def test_first_matching_bind_wins(tmp_path: Path) -> None:
    p = tmp_path / "config.toml"
    p.write_text(EXAMPLE)
    c = load(p)
    assert c.gestures.long_blink == 0.5
    yt = c.find(GestureKind.LONG_BLINK, _client("firefox", "foo - YouTube"))
    assert yt is not None and yt.exec == "ydotool key 57:1 57:0"
    ff = c.find(GestureKind.LONG_BLINK, _client("firefox", "GitHub"))
    assert ff is not None and ff.exec == "echo firefox"
    other = c.find(GestureKind.LONG_BLINK, _client("kitty", "zsh"))
    assert other is not None and other.action == "focus"
    assert c.find(GestureKind.LONG_BLINK, None) is other
    assert c.find(GestureKind.WINK_LEFT, _client("kitty", "zsh")) is None


@pytest.mark.parametrize(
    ("d", "message"),
    [
        (
            {"bind": [{"gesture": "wink", "exec": "x"}]},
            "bind[0].gesture: must be one of",
        ),
        ({"bind": [{"gesture": "long_blink"}]}, "needs action or exec"),
        ({"bind": [{"gesture": "long_blink", "action": "x"}]}, "bind[0].action"),
        (
            {"bind": [{"gesture": "long_blink", "exec": "x", "klass": "a"}]},
            "unknown keys: klass",
        ),
        (
            {"bind": [{"gesture": "long_blink", "exec": "x", "class": "("}]},
            "invalid regex",
        ),
        ({"gestures": {"long": 1}}, "gestures: unknown keys: long"),
        ({"gestures": {"long_blink": "1"}}, "must be a number"),
        ({"binds": []}, "unknown keys: binds"),
    ],
)
def test_errors(d: dict, message: str) -> None:
    with pytest.raises(
        ConfigError, match=message.replace("[", r"\[").replace("]", r"\]")
    ):
        parse(d)


def test_toml_syntax_error_names_file(tmp_path: Path) -> None:
    p = tmp_path / "config.toml"
    p.write_text("[[bind]\n")
    with pytest.raises(ConfigError, match="config.toml"):
        load(p)


def test_camera_and_focus() -> None:
    c = parse(
        {
            "camera": {"device": "/dev/video2", "width": 1920, "height": 1080},
            "focus": {"enabled": True, "dwell": 0.3},
        }
    )
    assert c.camera == CameraConfig("/dev/video2", 1920, 1080, None)
    assert c.focus == FocusConfig(True, 0.3)
    assert parse({"camera": {"device": 1}}).camera.device == "1"


@pytest.mark.parametrize(
    ("d", "message"),
    [
        ({"camera": {"width": 1920}}, "both width and height"),
        ({"camera": {"fps": 0}}, "camera.fps"),
        ({"camera": {"zoom": 2}}, "unknown keys: zoom"),
        ({"focus": {"enabled": "yes"}}, "focus.enabled"),
        ({"focus": {"dwell": -1}}, "focus.dwell"),
    ],
)
def test_camera_and_focus_errors(d: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        parse(d)
