"""データやキャッシュの置き場所と、MediaPipe のモデルの取得。"""

import os
import sys
import urllib.request
from pathlib import Path

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)


def _xdg(var: str, fallback: str) -> Path:
    base = os.environ.get(var) or str(Path.home() / fallback)
    return Path(base) / "weyeland"


def data_dir() -> Path:
    return _xdg("XDG_DATA_HOME", ".local/share")


def cache_dir() -> Path:
    return _xdg("XDG_CACHE_HOME", ".cache")


def config_dir() -> Path:
    return _xdg("XDG_CONFIG_HOME", ".config")


def config_path() -> Path:
    return config_dir() / "config.toml"


def named_config_path(value: str) -> Path:
    """--config の値を、設定ファイルのパスにする。

    / を含めばそのままパスとして扱う。含まなければ名前とみなし、
    config_dir() の NAME.toml にする (NAME.toml と書いてもよい)。
    """
    if "/" in value:
        return Path(value).expanduser()
    name = value if value.endswith(".toml") else f"{value}.toml"
    return config_dir() / name


def gaze_model_path() -> Path:
    return data_dir() / "model.json"


def eye_model_path() -> Path:
    return data_dir() / "eyes.json"


def samples_path() -> Path:
    return data_dir() / "samples.jsonl"


def face_landmarker_path() -> Path:
    """Face Landmarker のモデルを返す。なければダウンロードする。"""
    path = cache_dir() / "face_landmarker.task"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {MODEL_URL} -> {path}", file=sys.stderr)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.rename(path)
    return path
