import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.training import models, train
from src.training.config import Config
from src.training.models.base import HISTORY
from tests.unit.test_training_dataset import project


class FakeModel(models.Detector):
    """Learns nothing and always finds the same drink."""

    def __init__(self, confidence):
        self.confidence = confidence

    def fit(self, data, transforms, config):
        self.images = len(list((data / "train/images").iterdir()))
        self.transforms = transforms

    def predict(self, image):
        return np.array([[0, 0, 10, 10]]), np.array([1]), np.array([self.confidence])

    def save(self, folder):
        (folder / "model.txt").write_text(str(self.confidence))

    def load(self, folder):
        self.confidence = float((folder / "model.txt").read_text())

    def history(self):
        rows = [[1, 3, 3, 0.1], [2, 2, 2, 0.3], [3, 1, 3, 0.2]]
        return pd.DataFrame(rows, columns=HISTORY)


def test_training_works_from_start_to_finish(tmp_path, monkeypatch):
    config, clean, splits = project(tmp_path, ["geometric", "copy_paste"])
    config.model, config.models = "fake", {"fake": {"confidence": 0.5}}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config.to_dict()))
    monkeypatch.setitem(models.MODELS, "fake", FakeModel)
    output = tmp_path / "output"
    command = ["train", "--config", path, "--clean", clean]
    command += ["--splits", splits, "--output", output]
    monkeypatch.setattr(sys, "argv", [str(part) for part in command])
    train.main()

    model = FakeModel(0)
    model.load(output / "model")
    assert model.predict(None)[2].tolist() == [0.5]
    scores = json.loads((output / "scores.json").read_text())
    assert scores["mAP50-95"] == 0  # the fake model never finds the real drink
    assert "ms_per_image" in scores and "training_minutes" in scores
    assert (scores["best_epoch"], scores["epochs"]) == (2, 3)
    for chart in ("map.png", "loss.png", "confusion_matrix.png"):
        assert (output / chart).exists()


def test_model_receives_the_images_and_the_transforms(tmp_path, monkeypatch):
    config, clean, splits = project(tmp_path, ["geometric"])
    config.model, config.models = "fake", {"fake": {"confidence": 0.5}}
    monkeypatch.setitem(models.MODELS, "fake", FakeModel)
    model = train.train(config, clean, splits, tmp_path / "output")
    assert model.images == 2
    assert len(model.transforms.transforms) == 2


def test_model_without_a_class_stops():
    config = Config.load(Path("configs/config.yaml"))
    config.model = "unknown"
    with pytest.raises(ValueError, match="unknown has no class"):
        models.create_model(config)
