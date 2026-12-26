import json

import numpy as np

from weyeland import heatmap
from weyeland.hyprland import Rect


def test_load_and_render(tmp_path):
    path = tmp_path / "rec.jsonl"
    lines = [
        {
            "type": "monitors",
            "monitors": [{"name": "A", "x": 0, "y": 0, "w": 400, "h": 200}],
        }
    ]
    lines += [{"type": "gaze", "x": 300, "y": 50, "fixation": True} for _ in range(20)]
    lines += [{"type": "gaze", "x": 50, "y": 150, "fixation": False} for _ in range(5)]
    path.write_text("\n".join(json.dumps(d) for d in lines) + "\n")

    rec = heatmap.load(path)
    assert rec.monitors == [Rect(0, 0, 400, 200)]
    assert rec.points.shape == (25, 2)
    assert rec.fixation.sum() == 20

    img = heatmap.render(rec, scale=0.5, sigma=10)
    assert img.shape == (100, 200, 3)

    d = heatmap.density(rec.points, Rect(0, 0, 400, 200), 0.5, 10)
    y, x = np.unravel_index(np.argmax(d), d.shape)
    assert (x, y) == (150, 25)


def test_bounds_without_monitors():
    pts = np.array([[10.0, 20.0], [110.0, 70.0]])
    assert heatmap.bounds([], pts) == Rect(10, 20, 101, 51)
