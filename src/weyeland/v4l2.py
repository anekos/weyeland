"""V4L2 のカメラが出せる解像度とフレームレートを、ioctl で調べる。"""

import errno
import fcntl
import os
import struct
from dataclasses import dataclass


def _iowr(nr: int, size: int) -> int:
    return (3 << 30) | (size << 16) | (ord("V") << 8) | nr


# struct v4l2_frmsizeenum: index, pixel_format, type, union (6 個), reserved[2]
_FRMSIZE = struct.Struct("<3I6I2I")
# struct v4l2_frmivalenum: index, pixel_format, width, height, type, union (6 個), reserved[2]
_FRMIVAL = struct.Struct("<5I6I2I")
VIDIOC_ENUM_FRAMESIZES = _iowr(74, _FRMSIZE.size)
VIDIOC_ENUM_FRAMEINTERVALS = _iowr(75, _FRMIVAL.size)
_DISCRETE = 1


def fourcc(code: str) -> int:
    a, b, c, d = (ord(ch) for ch in code)
    return a | (b << 8) | (c << 16) | (d << 24)


MJPG = fourcc("MJPG")


@dataclass(frozen=True)
class Mode:
    width: int
    height: int
    fps: float
    """この解像度で出せるいちばん高いフレームレート"""


def _enum(fd: int, request: int, s: struct.Struct, head: tuple[int, ...]) -> list:
    out = []
    for index in range(256):
        buf = bytearray(s.pack(index, *head, *[0] * (s.size // 4 - 1 - len(head))))
        try:
            fcntl.ioctl(fd, request, buf, True)
        except OSError as e:
            if e.errno == errno.EINVAL:
                break  # 列挙の終わり (その形式に対応していないときも)
            raise
        out.append(s.unpack(buf))
    return out


def _max_fps(fd: int, pixfmt: int, width: int, height: int) -> float:
    best = 0.0
    for v in _enum(fd, VIDIOC_ENUM_FRAMEINTERVALS, _FRMIVAL, (pixfmt, width, height)):
        kind, num, den = v[4], v[5], v[6]
        # 離散なら (num, den) が 1 つの間隔。段階的なら最初が最小の間隔
        if num:
            best = max(best, den / num)
        if kind != _DISCRETE:
            break
    return best


def modes(device: str, pixfmt: int = MJPG) -> list[Mode]:
    """device が pixfmt で出せる解像度と、それぞれの最高フレームレート。"""
    fd = os.open(device, os.O_RDWR | os.O_NONBLOCK)
    try:
        out = []
        for v in _enum(fd, VIDIOC_ENUM_FRAMESIZES, _FRMSIZE, (pixfmt,)):
            kind = v[2]
            if kind == _DISCRETE:
                w, h = v[3], v[4]
            else:
                # stepwise / continuous: min_w, max_w, step_w, min_h, max_h, step_h
                w, h = v[4], v[7]
            out.append(Mode(w, h, _max_fps(fd, pixfmt, w, h)))
            if kind != _DISCRETE:
                break
        return out
    finally:
        os.close(fd)


def pick(modes: list[Mode], fps: float) -> Mode | None:
    """fps 以上を出せるうちで、いちばん画素の多い解像度。"""
    ok = [m for m in modes if m.fps >= fps - 0.5]
    return max(ok, key=lambda m: (m.width * m.height, m.fps), default=None)
