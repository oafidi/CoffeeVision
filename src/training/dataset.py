"""Prepare the train and validation images."""

import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from src.data.box import Box

from .augment import CLASS_NAMES, CopyPaste, cut_drinks
from .config import Config

FOLDERS = {"train": "train", "val": "valid"}
BORDER = 114  # grey


def read_labels(path: Path, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the boxes, as [x1, y1, x2, y2] in pixels, and the labels."""
    rows = [Box.parse(line) for line in path.read_text().splitlines() if line.strip()]
    edges = np.array([row.edges for row in rows]).reshape(-1, 4)
    boxes = edges[:, [0, 2, 1, 3]].clip(0, 1) * [width, height, width, height]
    return boxes, np.array([row.class_id for row in rows], dtype=int)


def write_labels(path: Path, boxes: np.ndarray, labels: np.ndarray, size: int) -> None:
    """Write the boxes of a square image in YOLO format."""
    rows = []
    for (x1, y1, x2, y2), label in zip(boxes / size, labels):
        box = Box(int(label), (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
        rows.append(box.to_row() + "\n")
    path.write_text("".join(rows))


def letterbox(
    image: np.ndarray, boxes: np.ndarray, size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Resize to a square without changing the proportions, and add grey borders."""
    height, width = image.shape[:2]
    scale = size / max(height, width)
    new_width, new_height = round(width * scale), round(height * scale)
    left, top = (size - new_width) // 2, (size - new_height) // 2

    square = np.full((size, size, 3), BORDER, dtype=np.uint8)
    square[top : top + new_height, left : left + new_width] = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    ratio = np.array([new_width / width, new_height / height] * 2)
    return square, boxes * ratio + [left, top, left, top]


class TrainingDataset:
    """The images of data/clean, prepared with the settings of the config."""

    def __init__(self, config: Config, clean: Path, splits: Path) -> None:
        self.config, self.clean = config, clean
        table = pd.read_csv(splits)
        self.ids = {
            split: table.image_id[table.split == split].tolist() for split in FOLDERS
        }
        for split, ids in self.ids.items():
            if not ids:
                raise ValueError(f"No {split} images in {splits}")

    def prepare(self, output: Path) -> Path:
        """Save the images in YOLO format and return their folder."""
        if output.exists():
            shutil.rmtree(output)
        copy_paste, drinks = None, []
        if "copy_paste" in self.config.augmentation:
            settings = self.config.augmentations["copy_paste"]
            copy_paste = CopyPaste(**settings, seed=self.config.seed)
            drinks = self.cut_train_drinks(copy_paste.classes)

        for split, folder in FOLDERS.items():
            for name in ("images", "labels"):
                (output / folder / name).mkdir(parents=True)
            for image_id in self.ids[split]:
                image, boxes, labels = self.load(image_id)
                if copy_paste and split == "train":
                    image, boxes, labels = copy_paste.apply(
                        image, boxes, labels, drinks
                    )
                self.save(output / folder, image_id, image, boxes, labels)

        data = {
            "path": str(output.resolve()),
            "train": "train/images",
            "val": "valid/images",
            "names": dict(enumerate(CLASS_NAMES)),
        }
        (output / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
        return output

    def cut_train_drinks(self, classes: set[int]) -> list[tuple[np.ndarray, int]]:
        """Return the crops of these classes, from the train images only."""
        drinks = []
        for image_id in self.ids["train"]:
            crops = cut_drinks(*self.load(image_id))
            drinks += [(crop, label) for crop, label in crops if label in classes]
        return drinks

    def load(self, image_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the RGB image, its boxes and its labels."""
        path = next((self.clean / "images").glob(f"{image_id}.*"), None)
        image = None if path is None else cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(f"Cannot read {image_id} in {self.clean}/images")
        height, width = image.shape[:2]
        labels = self.clean / "labels" / f"{image_id}.txt"
        return (
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
            *read_labels(labels, width, height),
        )

    def save(self, folder, image_id, image, boxes, labels) -> None:
        size = self.config.image_size
        image, boxes = letterbox(image, boxes, size)
        path = folder / "images" / f"{image_id}.jpg"
        quality = [cv2.IMWRITE_JPEG_QUALITY, 95]
        if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR), quality):
            raise OSError(f"Cannot write {path}")
        write_labels(folder / "labels" / f"{image_id}.txt", boxes, labels, size)
