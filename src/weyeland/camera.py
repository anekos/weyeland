"""カメラ (V4L2) または動画ファイルからフレームを読む。"""

import time
from pathlib import Path
from typing import Self

import cv2
import numpy as np
from numpy.typing import NDArray

Frame = NDArray[np.uint8]


class CameraError(RuntimeError):
    pass


class Camera:
    def __init__(
        self,
        device: str = "/dev/video0",
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
    ) -> None:
        self.device = device
        path = Path(device)
        if device.isdigit():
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
