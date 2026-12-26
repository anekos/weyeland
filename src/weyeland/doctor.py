"""Hyprland との連携を一通り試して、どの書き方が効いたかを報告する。

テスト用のウィンドウを開き、各モニタへの移動、フォーカス、全画面、カーソル移動を実際にやってみる。
結果は画面に出し、詳しいログをファイルにも書く。
"""

import io
import os
import sys
import time
from collections.abc import Callable
from contextlib import redirect_stderr
from pathlib import Path

from weyeland import fonts, paths
from weyeland.hyprland import Client, Hyprland, HyprlandError, Monitor

WINDOW_TITLE = "weyeland-doctor"


def _open_window() -> Callable[[], None]:
    if os.environ.get("WAYLAND_DISPLAY"):
        os.environ.setdefault("SDL_VIDEODRIVER", "wayland,x11")
    import pygame

    pygame.init()
    pygame.display.set_caption(WINDOW_TITLE)
    pygame.display.set_mode((640, 360), pygame.RESIZABLE)
    font = fonts.load(pygame, 28)

    def pump() -> None:
        pygame.event.get()
        screen = pygame.display.get_surface()
        if screen is None:
            return
        screen.fill((30, 30, 60))
        img = font.render("weyeland doctor: 試しています...", True, (230, 230, 230))
        screen.blit(img, img.get_rect(center=screen.get_rect().center))
        pygame.display.flip()

    return pump


def _find_own(hypr: Hyprland, pump: Callable[[], None]) -> Client | None:
    pid = os.getpid()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        pump()
        try:
            mine = [c for c in hypr.clients() if c.pid == pid]
        except HyprlandError:
            mine = []
        if mine:
            return mine[0]
        time.sleep(0.1)
    return None


def run(hypr: Hyprland) -> int:
    log = io.StringIO()

    def out(s: str = "") -> None:
        print(s)
        log.write(s + "\n")

    try:
        version = hypr.json("version")
        out(f"Hyprland {version.get('tag') or version.get('version')}")
    except (HyprlandError, ValueError) as e:
        out(f"Hyprland version: unknown ({e})")
    out(f"dispatch mode (probe): {'lua' if hypr.lua else 'legacy'}")

    monitors = hypr.monitors()
    ids = hypr.workspace_ids()
    out("\nmonitors:")
    for m in monitors:
        r = m.rect
        ws = m.active_workspace
        out(
            f"  {m.name:10} x={r.x:.0f} y={r.y:.0f} {r.width:.0f}x{r.height:.0f}"
            f"  workspace={ws!r} (id={ids.get(ws)})"
            + ("  focused" if m.focused else "")
        )

    pump = _open_window()
    hypr.pump = pump
    hypr.verify_timeout = 1.5
    results: list[tuple[str, bool, str]] = []

    def step(label: str, fn: Callable[[], None]) -> bool:
        try:
            fn()
        except HyprlandError as e:
            results.append((label, False, str(e).splitlines()[0]))
            return False
        results.append((label, True, ""))
        return True

    # 終わったら元に戻すために覚えておく
    prev_focus = hypr.active_window()
    try:
        prev_cursor: tuple[float, float] | None = hypr.cursor_pos()
    except (HyprlandError, KeyError, ValueError):
        prev_cursor = None

    try:
        own = _find_own(hypr, pump)
        if own is None:
            out("\nerror: test window not found in `clients`")
            return 1
        out(f"\ntest window: {own.address} on workspace {own.workspace!r}")
        addr = own.address

        last: Monitor | None = None
        for m in monitors:
            ok = step(
                f"move window to {m.name} ({m.active_workspace})",
                lambda m=m: hypr.move_to_workspace_silent(addr, m.active_workspace),  # type: ignore[misc]
            )
            if ok:
                last = m
        step("focus window", lambda: hypr.focus_window(addr))
        if step("fullscreen on", lambda: hypr.set_fullscreen(addr, True)):
            c = hypr.client(addr)
            if c is not None and last is not None:
                same = c.rect == last.rect
                results.append(
                    (
                        f"fullscreen covers {last.name}",
                        same,
                        "" if same else f"window {c.rect}, monitor {last.rect}",
                    )
                )
            step("fullscreen off", lambda: hypr.set_fullscreen(addr, False))
        for m in monitors:
            cx = m.rect.x + m.rect.width / 2
            cy = m.rect.y + m.rect.height / 2
            # 毎回確かめたいので、覚えた書き方を忘れさせてから呼ぶ
            hypr._chosen.pop("move_cursor", None)
            step(f"move cursor to {m.name}", lambda: hypr.move_cursor(cx, cy))  # noqa: B023
    finally:
        hypr.pump = None
        # 後片付けの試行は報告に混ぜない
        attempts = list(hypr.attempts)
        with redirect_stderr(io.StringIO()):
            try:
                if prev_cursor is not None:
                    hypr.move_cursor(*prev_cursor)
                if prev_focus is not None:
                    hypr.focus_window(prev_focus.address)
            except HyprlandError:
                pass
        import pygame

        pygame.quit()

    out("\nresults:")
    for label, ok, detail in results:
        out(
            f"  [{'OK' if ok else 'NG'}] {label}" + (f"  -- {detail}" if detail else "")
        )
    out("\nworking commands:")
    for op, name in hypr.chosen().items():
        out(f"  {op}: {name}")
    out("\nall attempts:")
    for a in attempts:
        mark = (
            "OK" if a.verified else ("accepted, no effect" if a.accepted else "error")
        )
        out(f"  [{mark}] {a.op}\n      > {a.command}\n      < {a.reply or '(empty)'}")

    path = paths.cache_dir() / "doctor.log"
    _write(path, log.getvalue())
    print(f"\nlog: {path}", file=sys.stderr)
    return 0 if all(ok for _, ok, _ in results) else 1


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
