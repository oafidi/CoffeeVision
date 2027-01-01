import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.training.augment import build_transforms
from src.training.config import Config
from src.training.models import create_model
from src.training.models.base import HISTORY


class FakeYOLO:
    """Remembers what it receives, because the CI does not install Ultralytics."""

    def __init__(self, weights):
        self.weights = weights

    def train(self, **options):
        self.options = options

    def predict(self, image, **options):
        self.image, self.options = image, options
        boxes = SimpleNamespace(
            xyxy=torch.tensor([[1.0, 2.0, 3.0, 4.0]]),
            cls=torch.tensor([3.0]),
            conf=torch.tensor([0.5]),
        )
        return [SimpleNamespace(boxes=boxes)]

    def save(self, path):
        path.write_text("weights")


@pytest.fixture
def settings(monkeypatch):
    """Replace Ultralytics, and return its settings."""
    values = {"mlflow": True}
    fake = SimpleNamespace(YOLO=FakeYOLO, settings=values)
    monkeypatch.setitem(sys.modules, "ultralytics", fake)
    return values


@pytest.fixture
def config():
    config = Config.load(Path("configs/config.yaml"))
    config.model = "yolov9c"
    return config


def test_training_uses_the_config(settings, config, tmp_path):
    config.image_size = 960
    config.models["yolov9c"] = {
        "optimizer": "AdamW",
        "learning_rate": 0.002,
        "weight_decay": 0.1,
    }
    model = create_model(config)
    transforms = build_transforms(config.to_dict(), config.seed)
    model.fit(tmp_path / "dataset", transforms, config)

    options = model.model.options
    expected = {
        "data": str(tmp_path / "dataset/data.yaml"),
        "imgsz": 960,
        "epochs": config.training["epochs"],
        "patience": config.training["patience"],
        "batch": config.training["batch_size"],
        "seed": config.seed,
        "optimizer": "AdamW",
        "lr0": 0.002,
        "warmup_bias_lr": 0,
        "weight_decay": 0.1,
        "mosaic": 0,
        "fliplr": 0,
    }
    assert {name: options[name] for name in expected} == expected
    assert options["augmentations"] == transforms.transforms


def test_no_augmentation_sends_an_empty_list(settings, config, tmp_path):
    config.augmentation = []
    model = create_model(config)
    model.fit(tmp_path, build_transforms(config.to_dict()), config)
    assert model.model.options["augmentations"] == []  # None adds other transforms


def test_ultralytics_does_not_save_its_own_mlflow_run(settings, config):
    create_model(config)
    assert settings["mlflow"] is False


def test_history_reads_the_file_of_ultralytics(settings, config, tmp_path):
    model = create_model(config)
    model.fit(tmp_path / "dataset", build_transforms(config.to_dict()), config)
    (tmp_path / "yolov9c").mkdir()
    (tmp_path / "yolov9c/results.csv").write_text(
        "epoch,train/box_loss,train/cls_loss,train/dfl_loss,metrics/mAP50-95(B),"
        "val/box_loss,val/cls_loss,val/dfl_loss\n"
        "1,1,2,3,0.25,2,3,4\n"
    )
    history = model.history()
    assert list(history.columns) == HISTORY
    assert history.to_numpy().tolist() == [[1, 6, 9, 0.25]]


def test_predict_sends_bgr_and_returns_arrays(settings, config):
    model = create_model(config)
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[..., 0] = 200  # red
    boxes, labels, confidences = model.predict(image)

    assert model.model.image[0, 0].tolist() == [0, 0, 200]
    assert model.model.options["imgsz"] == 64
    assert model.model.options["conf"] == 0.001
    assert boxes.tolist() == [[1, 2, 3, 4]]
    assert labels.tolist() == [3] and labels.dtype.kind == "i"
    assert confidences.tolist() == [0.5]


def test_load_reads_the_saved_file(settings, config, tmp_path):
    model = create_model(config)
    model.save(tmp_path)
    model.load(tmp_path)
    assert model.model.weights == tmp_path / "best.pt"
    assert model.model.weights.is_file()
