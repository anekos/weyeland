from pathlib import Path

import numpy as np

from weyeland import eyes
from weyeland.eyes import EyeModel, ModelEyes, fit
from weyeland.features import EYE_IMAGE_LEFT, EYE_IMAGE_RIGHT
from weyeland.tracker import Observation

RNG = np.random.default_rng(0)


def _sample(label: str, can_wink_right: bool = True) -> np.ndarray:
    """カメラが右にあって顔が斜めに写るときの、ありそうな値。

    本人の左目は遠いので、閉じてもランドマークの開きはあまり減らない (0.30 -> 0.24)。
    右目を閉じると、左目も少し細く写る。blendshape も左右が混ざる。
    """
    lc = label in ("left", "both")
    rc = label in ("right", "both") and (can_wink_right or label == "both")
    open_l = 0.30 - 0.06 * lc - 0.03 * rc
    open_r = 0.32 - 0.25 * rc - 0.02 * lc
    blink_l = 0.15 + 0.35 * lc + 0.15 * rc
    blink_r = 0.10 + 0.70 * rc + 0.10 * lc
    v = np.array([open_l, open_r, blink_l, blink_r, 0.2, 0.2, 0.4, 0.0])
    noise = RNG.normal(0, [0.012, 0.012, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05])
    return v + noise


def _dataset(can_wink_right: bool = True, rounds: int = 4):
    x, labels, groups = [], [], []
    k = 0
    for _ in range(rounds):
        for label in ("open", "left", "right", "both"):
            for _ in range(40):
                x.append(_sample(label, can_wink_right))
                labels.append(label)
                groups.append(k)
            k += 1
    return np.array(x), labels, groups


def _obs(v: np.ndarray) -> Observation:
    # eye_vector はランドマークと blendshape から作るので、v に合うように組み立てる
    points = np.zeros((478, 2))
    for eye, (cx, opening) in (
        (EYE_IMAGE_RIGHT, (300.0, v[0])),
        (EYE_IMAGE_LEFT, (100.0, v[1])),
    ):
        corner_l, corner_r, upper, lower, iris = eye
        points[corner_l] = (cx - 50, 100)
        points[corner_r] = (cx + 50, 100)
        points[upper] = (cx, 100 - 50 * opening)
        points[lower] = (cx, 100 + 50 * opening)
        points[iris] = (cx, 100)
    features = np.zeros(9)
    features[2], features[3] = v[6], v[7]
    shapes = {
        "eyeBlinkLeft": v[2],
        "eyeBlinkRight": v[3],
        "eyeSquintLeft": v[4],
        "eyeSquintRight": v[5],
    }
    return Observation(
        t=0.0, points=points, matrix=np.eye(4), features=features, blendshapes=shapes
    )


def test_learns_wink_with_camera_at_the_side() -> None:
    model = fit(*_dataset())
    assert model.report is not None
    assert model.report.disabled == []
    assert min(model.report.accuracy.values()) > 0.9
    eyes = ModelEyes(model)
    assert eyes.update(_obs(_sample("left"))) == (True, False)
    eyes.reset()
    assert eyes.update(_obs(_sample("right"))) == (False, True)
    eyes.reset()
    assert eyes.update(_obs(_sample("both"))) == (True, True)
    eyes.reset()
    assert eyes.update(_obs(_sample("open"))) == (False, False)


def test_disables_wink_that_could_not_be_done() -> None:
    # 右目のウインクができず、右の段は両目を開けたままだった
    model = fit(*_dataset(can_wink_right=False))
    assert model.report is not None
    assert model.report.disabled == ["right"]
    assert "right" not in model.classes
    eyes = ModelEyes(model)
    for _ in range(20):
        assert eyes.update(_obs(_sample("open"))) == (False, False)


def test_save_and_load(tmp_path: Path) -> None:
    model = fit(*_dataset(rounds=2))
    path = tmp_path / "eyes.json"
    model.save(path)
    loaded = EyeModel.load(path)
    v = _sample("left")
    assert loaded.proba(v) == model.proba(v)
    assert loaded.report == model.report


def test_keeps_class_dragged_down_by_one_that_could_not_be_done(monkeypatch) -> None:
    # 右を閉じようとすると両目が細くなり、右と両目が混ざって両方の正解率が下がる。
    # 低い順に外すと、両目を先に外し、右も外れて、両目まで失う
    table = {
        ("open", "left", "right", "both"): {"right": 0.6, "both": 0.5},
        ("open", "left", "right"): {"right": 0.7},
        ("open", "left", "both"): {"both": 0.95},
        ("open", "left"): {},
    }

    def fake_cv(x, labels, groups, classes, l2):
        return {"open": 1.0, "left": 1.0} | table[tuple(classes)]

    monkeypatch.setattr(eyes, "_cv_accuracy", fake_cv)
    model = fit(*_dataset(rounds=2))
    assert model.report is not None
    assert model.report.disabled == ["right"]
    assert model.classes == ["open", "left", "both"]
    assert model.report.accuracy["both"] == 0.95


def test_skipped_class_is_disabled_without_accuracy() -> None:
    x, labels, groups = _dataset(rounds=2)
    keep = [i for i, c in enumerate(labels) if c != "right"]
    model = fit(x[keep], [labels[i] for i in keep], [groups[i] for i in keep])
    assert model.report is not None
    assert model.report.disabled == ["right"]
    assert "right" not in model.report.accuracy
    assert model.classes == ["open", "left", "both"]
