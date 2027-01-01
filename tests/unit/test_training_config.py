from pathlib import Path

import pytest
import yaml

from src.training.config import Config


def load(tmp_path, change=None):
    values = yaml.safe_load(Path("configs/config.yaml").read_text(encoding="utf-8"))
    if change:
        change(values)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(values))
    return Config.load(path)


def test_project_config_is_valid(tmp_path):
    load(tmp_path)


@pytest.mark.parametrize("model", ["yolov9c", "rfdetr_small", "hog_svm"])
def test_each_model_without_augmentation_is_valid(tmp_path, model):
    load(tmp_path, lambda c: c.update(model=model, augmentation=[]))


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda c: c.pop("seed"), "missing .*seed"),
        (lambda c: c.update(sizes=1), "unknown .*sizes"),
        (lambda c: c.update(model="yolo"), "Unknown model: yolo"),
        (lambda c: c.update(image_size=650), "multiple of 32"),
        (lambda c: c.update(image_size="640"), "multiple of 32"),
        (lambda c: c.update(seed=-1), "seed"),
        (lambda c: c.update(models=None), "models must have"),
        (lambda c: c["training"].update(epochs=0), "epochs"),
        (lambda c: c["training"].pop("patience"), "patience"),
        (
            lambda c: c["models"][c["model"]].update(learning_rate="1e-4"),
            "learning_rate is read as text",
        ),
        (lambda c: c.update(augmentation="geometric"), "must be a list"),
        (lambda c: c.update(augmentation=["mosaic"]), "Unknown augmentation: mosaic"),
        (
            lambda c: (
                c.update(augmentation=["geometric"]),
                c["augmentations"]["geometric"].update(flips=1),
            ),
            "Wrong augmentation settings.*flips",
        ),
        (
            lambda c: (
                c.update(augmentation=["geometric"]),
                c["augmentations"]["geometric"].update(flip=2),
            ),
            "Wrong augmentation settings",
        ),
        (
            lambda c: (
                c.update(augmentation=["copy_paste"]),
                c["augmentations"]["copy_paste"].update(classes=["beer"]),
            ),
            "beer",
        ),
    ],
)
def test_wrong_values_stop_with_a_clear_message(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        load(tmp_path, change)
