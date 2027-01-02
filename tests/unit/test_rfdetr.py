import sys
from pathlib import Path
from types import SimpleNamespace

import albumentations as A
import numpy as np
import pytest

from src.training.augment import build_transforms
from src.training.config import Config
from src.training.models import create_model
from src.training.models.base import HISTORY
from src.training.models.rfdetr import to_rfdetr


class FakeRFDETR:
    """Remembers what it receives, because the CI does not install RF-DETR."""

    def __init__(self, checkpoint=None):
        self.checkpoint = checkpoint

    @classmethod
    def from_checkpoint(cls, path):
        return cls(path.read_text())

    def train(self, **options):
        self.options = options
        output = Path(options["output_dir"])
        output.mkdir(parents=True)
        (output / "checkpoint_best_total.pth").write_text("best weights")

    def predict(self, image, **options):
        self.image, self.options = image, options
        return SimpleNamespace(
            xyxy=np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.float32),
            class_id=np.array([4, 5]),  # water, then "no object"
            confidence=np.array([0.5, 0.4], dtype=np.float32),
        )


@pytest.fixture
def config(monkeypatch):
    fake = SimpleNamespace(RFDETRSmall=FakeRFDETR)
    monkeypatch.setitem(sys.modules, "rfdetr", fake)
    config = Config.load(Path("configs/config.yaml"))
    config.model = "rfdetr_small"
    # Set here, because each experiment changes it in config.yaml.
    config.augmentation = ["geometric", "photometric"]
    return config


def test_training_uses_the_config(config, tmp_path):
    config.image_size = 960
    config.training = {"epochs": 7, "patience": 3, "batch_size": 4}
    config.models["rfdetr_small"] = {
        "learning_rate": 0.002,
        "lr_encoder": 0.003,
        "weight_decay": 0.1,
    }
    model = create_model(config)
    transforms = build_transforms(config.to_dict(), config.seed)
    model.fit(tmp_path / "dataset", transforms, config)

    options = model.model.options
    expected = {
        "dataset_dir": str(tmp_path / "dataset"),
        "resolution": 960,
        "epochs": 7,
        "early_stopping_patience": 3,
        "batch_size": 4,
        "grad_accum_steps": 4,
        "seed": config.seed,
        "lr": 0.002,
        "lr_encoder": 0.003,
        "weight_decay": 0.1,
        "multi_scale": False,
        "scale_jitter": False,
    }
    assert {name: options[name] for name in expected} == expected
    assert list(options["aug_config"]) == [
        "HorizontalFlip",
        "Affine",
        "ColorJitter",
        "GaussianBlur",
    ]


def test_transforms_are_the_same_after_the_conversion(config):
    transforms = build_transforms(config.to_dict()).transforms
    converted = to_rfdetr(build_transforms(config.to_dict()))
    rebuilt = [getattr(A, name)(**settings) for name, settings in converted.items()]
    assert [A.to_dict(t) for t in rebuilt] == [A.to_dict(t) for t in transforms]


def test_no_augmentation_sends_an_empty_dict(config, tmp_path):
    config.augmentation = []
    model = create_model(config)
    model.fit(tmp_path / "dataset", build_transforms(config.to_dict()), config)
    assert model.model.options["aug_config"] == {}  # None adds other transforms


def test_history_joins_the_rows_of_each_epoch(config, tmp_path):
    model = create_model(config)
    model.fit(tmp_path / "dataset", build_transforms(config.to_dict()), config)
    (tmp_path / "rfdetr_small/metrics.csv").write_text(
        "epoch,step,train/lr,train/loss,val/loss,val/mAP_50_95\n"
        "0,5,0.1,,,\n0,9,,,7,0.2\n0,9,,8,,\n"
        "1,15,0.1,,,\n1,19,,,5,0.3\n1,19,,6,,\n"
        "2,20,,,5,0.3\n"  # a last check after the training is not an epoch
    )
    history = model.history()
    assert list(history.columns) == HISTORY
    assert history.to_numpy().tolist() == [[1, 8, 7, 0.2], [2, 6, 5, 0.3]]


def test_predict_sends_rgb_and_removes_the_extra_class(config):
    model = create_model(config)
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[..., 0] = 200  # red
    boxes, labels, confidences = model.predict(image)

    assert model.model.image[0, 0].tolist() == [200, 0, 0]
    assert model.model.options["threshold"] == 0.001
    assert model.model.options["shape"] == (64, 64)
    assert boxes.tolist() == [[1, 2, 3, 4]]
    assert labels.tolist() == [4]
    assert confidences.tolist() == [0.5]


def test_best_checkpoint_is_saved_and_loaded(config, tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    model = create_model(config)
    model.fit(tmp_path / "dataset", build_transforms(config.to_dict()), config)
    model.save(first)

    loaded = create_model(config)
    loaded.load(first)
    assert loaded.model.checkpoint == "best weights"
    loaded.save(second)  # a loaded model can be saved again
    assert (second / "best.pth").read_text() == "best weights"
