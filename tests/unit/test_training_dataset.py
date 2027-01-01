from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from src.training.augment import CLASS_NAMES
from src.training.config import Config
from src.training.dataset import TrainingDataset, letterbox, read_labels

DRINK = (200, 40, 40)  # a red rectangle on a black image


def project(tmp_path, augmentation=()):
    """Create six small images, two per split, with one drink in each."""
    clean = tmp_path / "clean"
    (clean / "images").mkdir(parents=True)
    (clean / "labels").mkdir()
    rows = ["image_id,group,split"]
    for i, split in enumerate(["train", "train", "val", "val", "test", "test"]):
        image = np.zeros((200, 320, 3), dtype=np.uint8)
        image[80:140, 120:160] = DRINK
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(clean / f"images/image_{i}.png"), bgr)
        (clean / f"labels/image_{i}.txt").write_text("2 0.4375 0.55 0.125 0.3\n")
        rows.append(f"image_{i},{i},{split}")
    splits = tmp_path / "splits.csv"
    splits.write_text("\n".join(rows) + "\n")

    config = Config.load(Path("configs/config.yaml"))
    config.image_size = 160
    config.augmentation = list(augmentation)
    config.augmentations["copy_paste"].update(
        classes=["juice"], probability=1, distance=0.5, size=[1, 1]
    )
    return config, clean, splits


def prepare(tmp_path, augmentation=()):
    config, clean, splits = project(tmp_path, augmentation)
    return TrainingDataset(config, clean, splits).prepare(tmp_path / "output")


def names(folder):
    return sorted(path.stem for path in folder.iterdir())


@pytest.mark.parametrize("height, width", [(200, 320), (320, 200), (50, 80)])
def test_boxes_are_still_correct_after_the_resize(height, width):
    image = np.zeros((height, width, 3), dtype=np.uint8)
    box = np.array([width // 4, height // 4, width // 2, height // 2])
    image[box[1] : box[3], box[0] : box[2]] = 255
    square, boxes = letterbox(image, box[None], 160)

    assert square.shape == (160, 160, 3)
    ys, xs = np.nonzero(square[..., 0] > 190)  # the borders are 114
    found = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
    np.testing.assert_allclose(boxes[0], found, atol=1)
    x1, y1, x2, y2 = boxes[0]
    original = (box[2] - box[0]) / (box[3] - box[1])
    assert (x2 - x1) / (y2 - y1) == pytest.approx(original, rel=0.02)


def test_saved_files_have_the_right_colours_and_boxes(tmp_path):
    output = prepare(tmp_path)
    image = cv2.imread(str(output / "train/images/image_0.jpg"))
    boxes, labels = read_labels(output / "train/labels/image_0.txt", 160, 160)
    np.testing.assert_allclose(boxes, [[60, 70, 80, 100]], atol=0.01)
    assert labels.tolist() == [2]
    np.testing.assert_allclose(image[85, 70, ::-1], DRINK, atol=8)


def test_test_images_are_never_read_or_saved(tmp_path):
    config, clean, splits = project(tmp_path, ["copy_paste"])
    for i in (4, 5):
        (clean / f"images/image_{i}.png").unlink()
        (clean / f"labels/image_{i}.txt").unlink()
    output = TrainingDataset(config, clean, splits).prepare(tmp_path / "output")
    assert names(output / "train/images") == ["image_0", "image_1"]
    assert names(output / "valid/images") == ["image_2", "image_3"]


def test_copy_paste_changes_only_the_train_images(tmp_path):
    normal = prepare(tmp_path / "a")
    pasted = prepare(tmp_path / "b", ["copy_paste"])
    for folder, same in (("train", False), ("valid", True)):
        for kind in ("images", "labels"):
            for path in (normal / folder / kind).iterdir():
                other = pasted / folder / kind / path.name
                assert (path.read_bytes() == other.read_bytes()) is same


def test_pasted_drinks_come_only_from_train(tmp_path):
    config, clean, splits = project(tmp_path, ["copy_paste"])
    dataset = TrainingDataset(config, clean, splits)
    loaded = []
    load = dataset.load
    dataset.load = lambda image_id: loaded.append(image_id) or load(image_id)
    assert len(dataset.cut_train_drinks({2})) == 2
    assert loaded == ["image_0", "image_1"]


def test_images_without_drinks_are_kept(tmp_path):
    config, clean, splits = project(tmp_path, ["copy_paste"])
    (clean / "labels/image_0.txt").write_text("")
    output = TrainingDataset(config, clean, splits).prepare(tmp_path / "output")
    assert (output / "train/images/image_0.jpg").is_file()
    assert (output / "train/labels/image_0.txt").read_text() == ""


def test_a_second_run_removes_the_old_images(tmp_path):
    config, clean, splits = project(tmp_path)
    output = TrainingDataset(config, clean, splits).prepare(tmp_path / "output")
    splits.write_text("image_id,group,split\nimage_0,0,train\nimage_2,2,val\n")
    TrainingDataset(config, clean, splits).prepare(output)
    assert names(output / "train/images") == ["image_0"]


def test_missing_image_or_empty_split_stops(tmp_path):
    config, clean, splits = project(tmp_path)
    (clean / "images/image_0.png").unlink()
    with pytest.raises(FileNotFoundError, match="image_0"):
        TrainingDataset(config, clean, splits).prepare(tmp_path / "output")
    splits.write_text("image_id,group,split\nimage_1,1,train\n")
    with pytest.raises(ValueError, match="No val images"):
        TrainingDataset(config, clean, splits)


def test_data_yaml_has_the_classes_in_order(tmp_path):
    data = yaml.safe_load((prepare(tmp_path) / "data.yaml").read_text())
    assert tuple(data["names"].values()) == CLASS_NAMES
    for split in ("train", "val"):
        assert (Path(data["path"]) / data[split]).is_dir()
