"""カメラ (V4L2) または動画ファイルからフレームを読む。"""

import sys
import time
from pathlib import Path
from typing import Self

import cv2
import numpy as np
from numpy.typing import NDArray

from weyeland import v4l2

Frame = NDArray[np.uint8]


class CameraError(RuntimeError):
    pass


FALLBACK_SIZE = (1280, 720)


def _largest(device: str, fps: int) -> tuple[int, int]:
    """MJPG で fps を出せる、いちばん大きい解像度。調べられなければ 1280x720。"""
    try:
        mode = v4l2.pick(v4l2.modes(device), fps)
    except OSError as e:
        print(f"warning: cannot list camera modes of {device}: {e}", file=sys.stderr)
        return FALLBACK_SIZE
    if mode is None:
        print(
            f"warning: {device} has no MJPG mode with {fps} fps; using 1280x720",
            file=sys.stderr,
        )
        return FALLBACK_SIZE
    return mode.width, mode.height


class Camera:
    def __init__(
        self,
        device: str = "/dev/video0",
        width: int | None = None,
        height: int | None = None,
        fps: int = 30,
    ) -> None:
        """width と height を省くと、fps を出せるうちでいちばん大きい解像度にする。"""
        self.device = device
        path = Path(device)
        node = device
        if device.isdigit():
            node = f"/dev/video{device}"
            self.cap = cv2.VideoCapture(int(device), cv2.CAP_V4L2)
            self._is_file = False
        elif path.is_file():
            # 動画ファイル (テストや、録画した映像での調整用)
            self.cap = cv2.VideoCapture(device)
            self._is_file = True
        else:
            self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
            self._is_file = False
        if not self.cap.isOpened():
            raise CameraError(f"cannot open camera: {device}")
        if not self._is_file:
            # USB カメラは MJPG でないと高解像度で fps が出ないことが多い
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))
            if width is None or height is None:
                width, height = _largest(node, fps)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, fps)
            # 溜まったフレームで遅れないように
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    @property
    def size(self) -> tuple[int, int]:
        return (
            int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

    @property
    def fps(self) -> float:
        return float(self.cap.get(cv2.CAP_PROP_FPS))

    def describe(self) -> str:
        w, h = self.size
        if self._is_file:
            return f"{self.device} (file) {w}x{h}"
        code = int(self.cap.get(cv2.CAP_PROP_FOURCC))
        fourcc = "".join(chr((code >> 8 * i) & 0xFF) for i in range(4))
        return f"{self.device} {w}x{h} {fourcc} {self.fps:g}fps"

    def read(self) -> tuple[float, Frame]:
        """(monotonic な時刻 [秒], BGR のフレーム) を返す。動画ファイルの末尾では最初に戻る。"""
        ok, frame = self.cap.read()
        if not ok and self._is_file:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        if not ok or frame is None:
            raise CameraError(f"failed to read frame from {self.device}")
        return time.monotonic(), np.asarray(frame, dtype=np.uint8)

    def close(self) -> None:
        self.cap.release()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
