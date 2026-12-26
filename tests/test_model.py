import numpy as np
import pytest

from weyeland import samples
from weyeland.features import FEATURE_NAMES
from weyeland.model import GazeModel
from weyeland.samples import Sample


def _synthetic(n_targets: int = 9, per: int = 30, noise: float = 0.002, seed: int = 0):
    """視線の特徴量が画面座標とほぼ線形に対応する、作り物のデータ。"""
    rng = np.random.default_rng(seed)
    out = []
    grid = [(x, y) for y in (100, 540, 980) for x in (100, 960, 1820)][:n_targets]
    k = len(FEATURE_NAMES)
    for i, (tx, ty) in enumerate(grid):
        for _ in range(per):
            f = rng.normal(0, 0.01, k)
            f[0] = (tx - 960) / 4000 + rng.normal(0, noise)
            f[1] = (ty - 540) / 4000 + rng.normal(0, noise)
            f[-1] = 0.25 + rng.normal(0, 0.01)
            out.append(Sample("s", i, (float(tx), float(ty)), f))
    return out


def test_fit_and_predict():
    data = _synthetic()
    model, report = samples.fit(data)
    assert report.n_targets == 9
    assert report.cv_error < 60
    assert report.train_error < 30
    x, y = model.predict(data[0].features)
    assert (x, y) == pytest.approx((100, 100), abs=40)


def test_save_load(tmp_path):
    model, _ = samples.fit(_synthetic())
    path = tmp_path / "m.json"
    model.save(path)
    loaded = GazeModel.load(path)
    f = _synthetic(seed=1)[5].features
    assert loaded.predict(f) == pytest.approx(model.predict(f))


def test_needs_three_targets():
    with pytest.raises(ValueError):
        samples.fit(_synthetic(n_targets=2))


def test_blink_samples_dropped():
    data = _synthetic()
    blink = data[0].features.copy()
    blink[-1] = 0.01
    data.append(Sample("s", 0, (100, 100), blink))
    assert len(samples.drop_blinks(data)) == len(data) - 1


def test_blinks_judged_per_target():
    """下を見てまぶたが下がったターゲットのサンプルを、まばたき扱いで捨てない。"""
    data = _synthetic()
    for s in data:
        if s.target[1] > 900:
            s.features[-1] = 0.1  # ほかのターゲットの半分以下
    assert len(samples.drop_blinks(data)) == len(data)


def test_samples_roundtrip(tmp_path):
    path = tmp_path / "s.jsonl"
    data = _synthetic(per=2)
    samples.append(path, data[:5])
    samples.append(path, data[5:])
    loaded = samples.load(path)
    assert len(loaded) == len(data)
    assert loaded[3].target == data[3].target
    np.testing.assert_allclose(loaded[3].features, data[3].features)


def test_groups_distinguish_sessions():
    a = Sample("a", 0, (0, 0), np.zeros(len(FEATURE_NAMES)))
    b = Sample("b", 0, (0, 0), np.zeros(len(FEATURE_NAMES)))
    _, _, g = samples.to_arrays([a, b, a])
    assert list(g) == [0, 1, 0]


def test_report_saved_with_model(tmp_path):
    model, report = samples.fit(_synthetic())
    path = tmp_path / "m.json"
    model.save(path)
    assert GazeModel.load(path).report == report


def test_load_model_without_report(tmp_path):
    """report のない古いモデルも読める。"""
    model, _ = samples.fit(_synthetic())
    d = model.to_dict()
    del d["report"]
    assert GazeModel.from_dict(d).report is None
