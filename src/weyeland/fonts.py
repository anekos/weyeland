"""画面に日本語を出すためのフォント。

pygame の既定のフォントには日本語の字形がないので、fontconfig で日本語のフォントを探す。
環境変数 WEYELAND_FONT でフォントファイルを指定することもできる。
"""

import functools
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

FONT_ENV = "WEYELAND_FONT"


def _fc(*args: str) -> str:
    try:
        return subprocess.run(
            args, capture_output=True, text=True, check=True, timeout=5
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


@functools.cache
def japanese_font_path() -> Path | None:
    """日本語を表示できるフォントファイル。見つからなければ None。"""
    env = os.environ.get(FONT_ENV)
    if env:
        if Path(env).is_file():
            return Path(env)
        print(f"warning: {FONT_ENV}={env} is not a file", file=sys.stderr)
    if shutil.which("fc-match") is None:
        return None
    # fc-match は合うものがなくても何か返すので、日本語に対応したフォントの一覧と突き合わせる
    japanese = set(_fc("fc-list", ":lang=ja", "--format=%{file}\n").splitlines())
    for pattern in ("sans-serif:lang=ja", "sans:lang=ja"):
        path = _fc("fc-match", "--format=%{file}", pattern).strip()
        if path in japanese:
            return Path(path)
    return Path(min(japanese)) if japanese else None


def load(pygame: Any, size: int) -> Any:
    """日本語を表示できる pygame のフォント。なければ既定のフォント (日本語は豆腐になる)。"""
    path = japanese_font_path()
    if path is None:
        _warn_once()
        return pygame.font.Font(None, size)
    return pygame.font.Font(str(path), size)


@functools.cache
def _warn_once() -> None:
    print(
        "warning: no Japanese font found; install one (e.g. noto-fonts-cjk)"
        f" or set {FONT_ENV}=/path/to/font",
        file=sys.stderr,
    )
