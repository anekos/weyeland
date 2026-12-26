import errno

import pytest

from weyeland import v4l2
from weyeland.v4l2 import Mode, pick

# 4K は 15 fps しか出ないカメラ
SIZES = [(640, 480), (1920, 1080), (3840, 2160)]
FPS = {(640, 480): [60, 30], (1920, 1080): [30], (3840, 2160): [15]}


def fake_ioctl(fd: int, request: int, buf: bytearray, mutate: bool) -> int:
    if request == v4l2.VIDIOC_ENUM_FRAMESIZES:
        v = list(v4l2._FRMSIZE.unpack(buf))
        index, pixfmt = v[0], v[1]
        if pixfmt != v4l2.MJPG or index >= len(SIZES):
            raise OSError(errno.EINVAL, "end")
        v[2] = 1
        v[3], v[4] = SIZES[index]
        buf[:] = v4l2._FRMSIZE.pack(*v)
        return 0
    if request == v4l2.VIDIOC_ENUM_FRAMEINTERVALS:
        v = list(v4l2._FRMIVAL.unpack(buf))
        index, size = v[0], (v[2], v[3])
        rates = FPS[size]
        if index >= len(rates):
            raise OSError(errno.EINVAL, "end")
        v[4] = 1
        v[5], v[6] = 1, rates[index]
        buf[:] = v4l2._FRMIVAL.pack(*v)
        return 0
    raise AssertionError(request)


def test_ioctl_numbers_match_kernel_headers() -> None:
    # gcc で <linux/videodev2.h> から出した値
    assert v4l2.VIDIOC_ENUM_FRAMESIZES == 3224131146
    assert v4l2.VIDIOC_ENUM_FRAMEINTERVALS == 3224655435


def test_lists_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(v4l2.os, "open", lambda *_: 3)
    monkeypatch.setattr(v4l2.os, "close", lambda _: None)
    monkeypatch.setattr(v4l2.fcntl, "ioctl", fake_ioctl)
    modes = v4l2.modes("/dev/video0")
    assert modes == [
        Mode(640, 480, 60.0),
        Mode(1920, 1080, 30.0),
        Mode(3840, 2160, 15.0),
    ]
    assert pick(modes, 30) == Mode(1920, 1080, 30.0)
    assert pick(modes, 15) == Mode(3840, 2160, 15.0)
    assert pick(modes, 120) is None
    assert v4l2.modes("/dev/video0", v4l2.fourcc("YUYV")) == []
