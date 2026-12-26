"""MediaPipe Face Landmarker でランドマークを取り、特徴量にする。"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from numpy.typing import NDArray

from weyeland import features
from weyeland.camera import Frame

Array = NDArray[np.float64]


@dataclass(frozen=True)
class Observation:
    t: float
    points: Array
    """(478, 2) のピクセル座標"""
    matrix: Array
    """顔の変換行列 (4x4)。平行移動の単位は cm"""
    features: Array
    blendshapes: dict[str, float] = field(default_factory=dict)
    """MediaPipe の blendshape (eyeBlinkLeft など) の 0〜1 のスコア"""


class FaceTracker:
    def __init__(self, model_path: Path) -> None:
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_facial_transformation_matrixes=True,
            output_face_blendshapes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ms = -1

    def process(self, t: float, frame: Frame) -> Observation | None:
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # VIDEO モードではタイムスタンプが単調増加でないといけない
        ms = max(int(t * 1000), self._last_ms + 1)
        self._last_ms = ms
        result = self._landmarker.detect_for_video(image, ms)
        if not result.face_landmarks or not result.facial_transformation_matrixes:
            return None
        lms = result.face_landmarks[0]
        points = np.array([(p.x * w, p.y * h) for p in lms], dtype=np.float64)
        matrix = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float64)
        try:
            feats = features.extract(points, matrix)
        except ValueError:
            return None
        shapes = (
            {c.category_name: float(c.score) for c in result.face_blendshapes[0]}
            if result.face_blendshapes
            else {}
        )
        return Observation(
            t=t, points=points, matrix=matrix, features=feats, blendshapes=shapes
        )

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
