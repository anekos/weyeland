"""目が閉じているかを、目ごとに判定する。

2 つのやり方がある。

- ThresholdEyes: まぶたの開きを、開いているときの直近の中央値と比べる。設定なしで動く
- ModelEyes: `weyeland calibrate-eyes` で集めたデータで学習した分類器を使う。
  カメラが横にあって顔が斜めに写ると、遠い側の目のまぶたの動きが小さくなり、反対の目まで
  閉じたように見えたりする。そうした写り方の癖ごと学習するので、ウインクを判定しやすい
"""

import json
import statistics
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from weyeland.features import FEATURE_NAMES, eye_openness
from weyeland.gesture import GestureParams
from weyeland.tracker import Observation

Array = NDArray[np.float64]

CLASSES = ("open", "left", "right", "both")
"""閉じている目。left と right は本人から見た向き"""

EYE_FEATURE_NAMES = (
    "open_left",
    "open_right",
    "blink_left",
    "blink_right",
    "squint_left",
    "squint_right",
    "yaw",
    "pitch",
)
# 二次の項まで使う特徴量の数 (EYE_FEATURE_NAMES の先頭から)
QUADRATIC = 6


def eye_vector(obs: Observation) -> Array:
    """EYE_FEATURE_NAMES の順に並んだ特徴量。

    blendshape の左右は MediaPipe の決め方のままにしておく。どちらの向きでも、
    分類器が学習で対応を覚えるので構わない。
    """
    left, right = eye_openness(obs.points)
    b = obs.blendshapes
    return np.array(
        [
            left,
            right,
            b.get("eyeBlinkLeft", 0.0),
            b.get("eyeBlinkRight", 0.0),
            b.get("eyeSquintLeft", 0.0),
            b.get("eyeSquintRight", 0.0),
            obs.features[FEATURE_NAMES.index("yaw")],
            obs.features[FEATURE_NAMES.index("pitch")],
        ]
    )


def _design(z: Array) -> Array:
    q = z[:, :QUADRATIC]
    return np.hstack([z, q**2, np.ones((len(z), 1))])


def _softmax(logits: Array) -> Array:
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _train(x: Array, y: NDArray[np.int64], n_classes: int, l2: float) -> Array:
    """多クラスのロジスティック回帰。x は設計行列。"""
    w = np.zeros((x.shape[1], n_classes))
    onehot = np.eye(n_classes)[y]
    # クラスごとのサンプル数の偏りを打ち消す重み
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    sample_w = (len(y) / (n_classes * np.maximum(counts, 1)))[y][:, None]
    lr = 0.5
    for _ in range(800):
        p = _softmax(x @ w)
        grad = x.T @ ((p - onehot) * sample_w) / len(y) + l2 * w
        w -= lr * grad
    return w


@dataclass(frozen=True)
class EyeReport:
    accuracy: dict[str, float]
    """クラスごとの正解率 (録画した区間ごとの交差検証)"""
    disabled: list[str]
    """正解率が低く、使わないことにしたクラス"""
    n_samples: int


@dataclass
class EyeModel:
    classes: list[str]
    mean: Array
    std: Array
    w: Array
    report: EyeReport | None = None

    def proba(self, v: Array) -> dict[str, float]:
        z = (v[None, :] - self.mean) / self.std
        p = _softmax(_design(z) @ self.w)[0]
        return {c: float(p[i]) for i, c in enumerate(self.classes)}

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(EYE_FEATURE_NAMES),
            "classes": self.classes,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "w": self.w.tolist(),
            "report": asdict(self.report) if self.report else None,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EyeModel":
        if d.get("feature_names") != list(EYE_FEATURE_NAMES):
            raise ValueError(
                "eye model was made with different features;"
                " run `weyeland calibrate-eyes` again"
            )
        r = d.get("report")
        return cls(
            classes=list(d["classes"]),
            mean=np.asarray(d["mean"], dtype=np.float64),
            std=np.asarray(d["std"], dtype=np.float64),
            w=np.asarray(d["w"], dtype=np.float64),
            report=EyeReport(**r) if r else None,
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict()))

    @classmethod
    def load(cls, path: Path) -> "EyeModel":
        return cls.from_dict(json.loads(path.read_text()))


def _fit(
    x: Array, labels: list[str], classes: list[str], l2: float
) -> tuple[Array, Array, Array]:
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-9] = 1.0
    y = np.array([classes.index(c) for c in labels], dtype=np.int64)
    w = _train(_design((x - mean) / std), y, len(classes), l2)
    return mean, std, w


def fit(
    x: Array,
    labels: list[str],
    groups: list[int],
    min_accuracy: float = 0.8,
    l2: float = 1e-3,
) -> EyeModel:
    """groups は録画した区間の番号。同じ区間のサンプルは学習と検証に分けない。

    交差検証で正解率が min_accuracy に届かないクラス (うまくできないウインクなど) は、
    使わないことにして学習し直す。そのクラスのジェスチャは出なくなる。
    """
    if "open" not in labels:
        raise ValueError("no samples with both eyes open")
    classes = [c for c in CLASSES if c in labels]
    disabled: list[str] = [c for c in CLASSES if c not in labels]

    def evaluate(classes: list[str]) -> dict[str, float]:
        keep = [i for i, c in enumerate(labels) if c in classes]
        return _cv_accuracy(
            x[keep],
            [labels[i] for i in keep],
            [groups[i] for i in keep],
            classes,
            l2,
        )

    def passing(acc: dict[str, float]) -> int:
        return sum(1 for c, v in acc.items() if c != "open" and v >= min_accuracy)

    acc = evaluate(classes)
    accuracy: dict[str, float] = dict(acc)
    while True:
        bad = [c for c in classes if c != "open" and acc[c] < min_accuracy]
        if not bad:
            break
        # できない動作が他のクラスと混ざると、そのクラスの正解率まで下がる。
        # 低い順に外すだけだと巻き添えで外れることがあるので、候補を 1 つずつ外して試し、
        # 基準を満たすクラスがいちばん多く残る外し方を選ぶ (同じなら正解率の低いほう)
        trials = []
        for c in bad:
            rest = [k for k in classes if k != c]
            trials.append((c, rest, evaluate(rest)))
        before = acc
        c, classes, acc = max(trials, key=lambda tr: (passing(tr[2]), -before[tr[0]]))
        disabled.append(c)
        accuracy |= acc
    keep = [i for i, c in enumerate(labels) if c in classes]
    xs = x[keep]
    ls = [labels[i] for i in keep]
    mean, std, w = _fit(xs, ls, classes, l2)
    report = EyeReport(
        accuracy={c: round(v, 3) for c, v in accuracy.items()},
        disabled=disabled,
        n_samples=len(ls),
    )
    return EyeModel(classes, mean, std, w, report)


def _cv_accuracy(
    x: Array, labels: list[str], groups: list[int], classes: list[str], l2: float
) -> dict[str, float]:
    """区間ごとに 1 つずつ外して学習し、外した区間を当てられたか。"""
    correct = dict.fromkeys(classes, 0)
    total = dict.fromkeys(classes, 0)
    g = np.array(groups)
    for held in sorted(set(groups)):
        test = g == held
        train = ~test
        train_labels = [c for c, m in zip(labels, train, strict=True) if m]
        if set(train_labels) != set(classes):
            continue  # そのクラスの区間が 1 つしかない
        mean, std, w = _fit(x[train], train_labels, classes, l2)
        p = _softmax(_design((x[test] - mean) / std) @ w)
        for c, k in zip(
            [c for c, m in zip(labels, test, strict=True) if m],
            p.argmax(axis=1),
            strict=True,
        ):
            total[c] += 1
            correct[c] += classes[k] == c
    return {c: correct[c] / total[c] if total[c] else 0.0 for c in classes}


class Eyes(Protocol):
    def update(self, obs: Observation) -> tuple[bool, bool]:
        """本人の (左目, 右目) が閉じているか。"""
        ...

    def reset(self) -> None: ...


class EyeState:
    """1 つの目が閉じているか。開いているときの値だけで基準 (中央値) を作る。"""

    def __init__(
        self, close_ratio: float, open_ratio: float, window: float = 5.0
    ) -> None:
        self.close_ratio = close_ratio
        self.open_ratio = open_ratio
        self.window = window
        self.closed = False
        self._history: deque[tuple[float, float]] = deque()

    def update(self, t: float, openness: float) -> bool:
        if self._history:
            ref = statistics.median(v for _, v in self._history)
            limit = self.open_ratio if self.closed else self.close_ratio
            self.closed = openness < ref * limit
        if not self.closed:
            self._history.append((t, openness))
            while t - self._history[0][0] > self.window:
                self._history.popleft()
        return self.closed

    def reset(self) -> None:
        self.closed = False
        self._history.clear()


class ThresholdEyes:
    def __init__(self, close_ratio: float = 0.55, open_ratio: float = 0.75) -> None:
        self.left = EyeState(close_ratio, open_ratio)
        self.right = EyeState(close_ratio, open_ratio)

    def update(self, obs: Observation) -> tuple[bool, bool]:
        left, right = eye_openness(obs.points)
        return self.left.update(obs.t, left), self.right.update(obs.t, right)

    def reset(self) -> None:
        self.left.reset()
        self.right.reset()


class ModelEyes:
    """分類器の確率に、閉じる側と開く側で別のしきい値を使う (ちらつかないように)。"""

    def __init__(self, model: EyeModel, close_p: float = 0.6, open_p: float = 0.4):
        self.model = model
        self.close_p = close_p
        self.open_p = open_p
        self.closed = (False, False)

    def update(self, obs: Observation) -> tuple[bool, bool]:
        p = self.model.proba(eye_vector(obs))
        both = p.get("both", 0.0)
        pl = p.get("left", 0.0) + both
        pr = p.get("right", 0.0) + both
        lc, rc = self.closed
        lc = pl > (self.open_p if lc else self.close_p)
        rc = pr > (self.open_p if rc else self.close_p)
        self.closed = (lc, rc)
        return self.closed

    def reset(self) -> None:
        self.closed = (False, False)


def make_eyes(params: GestureParams | None, model: EyeModel | None) -> Eyes:
    """学習した分類器があればそれを、なければしきい値で判定する。"""
    if model is not None:
        return ModelEyes(model)
    p = params or GestureParams()
    return ThresholdEyes(p.close_ratio, p.open_ratio)
