"""Exercise the Jetson configuration and camera pipeline without ROS or a GPU."""
from types import SimpleNamespace
import json

import numpy as np
import pytest
import yaml

from perception import calibration, vision


@pytest.fixture
def tools(monkeypatch):
    root = calibration.ROOT / "vision"
    monkeypatch.syspath_prepend(str(root))
    import yolo_dataset_tool as dataset
    import yolo_finetune as train
    from week07_vision_control import vision_common as common

    return SimpleNamespace(dataset=dataset, train=train, common=common,
                           config=common.load_config(dataset.DEFAULT_CONFIG))


def test_capture_and_project_share_one_purple_class(tools):
    cfg = tools.config
    project = yaml.safe_load((calibration.ROOT / "config.yaml").read_text(encoding="utf-8"))["vision"]
    assert cfg.names == {0: "purple_cube"}
    assert project["target_class"] == cfg.names[0]
    assert calibration.ROOT / project["detector_config"] == cfg.path
    assert calibration.ROOT / project["model_path"] == cfg.path_for("model")
    assert cfg.path_for("dataset").name != "week7"

    session = tools.dataset.AnnotationSession(cfg)
    session.boxes[0] = (20, 60, 40, 30)
    assert session.advance() and session.done
    box, = session.annotations((480, 640, 3))
    assert (box.class_id, box.keypoint) == (0, (40, 75))
    absent = tools.dataset.AnnotationSession(cfg)
    assert absent.advance(absent=True) and absent.done
    assert absent.annotations((480, 640, 3)) == []


def test_old_red_id_zero_cannot_be_reused(tools, tmp_path):
    legacy = tools.config.contract()
    legacy["classes"] = [{"name": "red_cube"}, *legacy["classes"], {"name": "tip"}]
    old_config = tmp_path / "vision.yaml"
    old_config.write_text(yaml.safe_dump({**tools.config.data, "classes": legacy["classes"]}))
    with pytest.raises(ValueError, match="purple_cube"):
        tools.common.load_config(old_config)
    for path in [tmp_path / "vision.json", tmp_path / "old.vision.json"]:
        path.write_text(json.dumps(legacy), encoding="utf-8")
    with pytest.raises(ValueError, match="클래스"):
        tools.dataset.ensure_dataset(tmp_path, tools.config)
    (tmp_path / "old.pt").touch()
    with pytest.raises(ValueError, match="클래스"):
        tools.common.load_model(tmp_path / "old.pt", tools.config)
    with pytest.raises(ValueError, match="ID"):
        tools.dataset.validate_label_text("1 0.5 0.5 0.2 0.2 0.5 0.5 2", tools.config)


def test_purple_fraction_cutoff_and_invalid_box(tools):
    hsv = dict(tools.config.data["inference"]["purple_hsv"], min_fraction=0.25)
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    frame[:5, :5] = (160, 30, 140)
    assert tools.common.has_purple_pixels(frame, [0, 0, 10, 10], hsv)
    assert not tools.common.has_purple_pixels(frame, [-1, 0, 10, 10], hsv)
    frame[0, 0] = (0, 0, 255)
    assert not tools.common.has_purple_pixels(frame, [0, 0, 10, 10], hsv)


def test_prepare_keeps_backgrounds_but_requires_purple_in_both_splits(tools, tmp_path):
    cfg = tools.config
    cfg.data["paths"]["dataset"] = str(tmp_path)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    for i in range(10):
        label = "0 0.5 0.5 0.2 0.2 0.5 0.5 2\n" if i < 2 else ""
        tools.dataset.save_sample(frame, label, tmp_path, cfg)
    assert tools.dataset.prepare_dataset(tmp_path, cfg) == (8, 2)
    data = yaml.safe_load((tmp_path / "dataset.yaml").read_text(encoding="utf-8"))
    assert data["names"] == {0: "purple_cube"}
    for split in ("train", "val"):
        labels = list((tmp_path / "labels" / split).glob("*.txt"))
        assert sum(bool(p.read_text().strip()) for p in labels) == 1
    for path in (tmp_path / "labels/val").glob("*.txt"):
        path.write_text("")
    with pytest.raises(ValueError, match="val.*purple_cube"):
        tools.train.fine_tune(SimpleNamespace(data=None), cfg)


class Boxes:
    # A single-class detector may give the red distractor a higher score.
    xyxy = np.array([[100, 100, 150, 150], [300, 200, 350, 250]])
    cls = np.array([0, 0])
    conf = np.array([0.99, 0.8])

    def __len__(self):
        return len(self.cls)


@pytest.mark.parametrize("purple_present", [True, False])
def test_only_purple_reaches_robot_observation(tools, monkeypatch, capsys, purple_present):
    import cv2

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[100:150, 100:150] = (0, 0, 255)
    if purple_present:
        frame[200:250, 300:350] = (160, 30, 140)
    model = SimpleNamespace(task="pose", names={0: "purple_cube"}, model=SimpleNamespace(kpt_shape=[1, 3]),
                            predict=lambda **kwargs: [SimpleNamespace(boxes=Boxes())])
    matrix = np.array([[0.0005, 0, 0.15], [0, -0.0005, 0.1], [0, 0, 1.]])
    monkeypatch.setattr(calibration, "load_calibration", lambda path: matrix)
    monkeypatch.setattr(tools.common, "load_model", lambda path, config: model)
    monkeypatch.setattr(cv2, "imread", lambda path: frame)
    vision.run("config.yaml", None, "test.png")
    packet = json.loads(capsys.readouterr().out)
    assert packet["valid"] is purple_present
    if purple_present:
        assert packet["confidence"] == 0.8
        assert packet["x_m"] == pytest.approx(0.3125, abs=0.001)
    else:
        assert packet["reason"] == "no_target"
        assert packet["x_m"] is None
