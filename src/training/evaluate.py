"""Score a model on prepared images, with the same code for every model."""

import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import torch
from torchmetrics.detection import MeanAveragePrecision
from torchvision.ops import box_iou

from .augment import CLASS_NAMES
from .dataset import read_labels
from .models import Detector

REFERENCE = 640  # all boxes are measured at this size, so "small" is always the same
# A drink is found if a box with enough confidence covers it well enough.
CONFIDENCE, IOU = 0.25, 0.5


def evaluate(model: Detector, folder: Path) -> dict[str, float]:
    """Return the scores of a model on a prepared folder, for example dataset/valid.

    A score that cannot be calculated is left out, for example the AP of a class
    that is not in the images.
    """
    metric = MeanAveragePrecision(class_metrics=True)
    times = []
    for image, real_boxes, real_labels in read_images(folder):
        start = time.perf_counter()
        boxes, labels, confidences = model.predict(image)
        times.append(time.perf_counter() - start)

        scale = REFERENCE / image.shape[0]
        found = to_tensors(boxes, labels, scale)
        found["scores"] = torch.as_tensor(confidences, dtype=torch.float32)
        metric.update([found], [to_tensors(real_boxes, real_labels, scale)])

    result = metric.compute()
    scores = {
        "mAP50-95": result["map"].item(),
        "mAP50": result["map_50"].item(),
        "mAP_small": result["map_small"].item(),
    }
    # With only one class, torchmetrics returns a number and not a list.
    classes = result["classes"].reshape(-1).tolist()
    for label, score in zip(classes, result["map_per_class"].reshape(-1).tolist()):
        scores[f"AP_{CLASS_NAMES[label]}"] = score
    # torchmetrics returns -1 when a score cannot be calculated.
    scores = {name: score for name, score in scores.items() if score >= 0}

    if len(times) > 1:  # the first image is slower: the model is still warming up
        scores["ms_per_image"] = 1000 * float(np.mean(times[1:]))
    return scores


def confusion_matrix(model: Detector, folder: Path) -> np.ndarray:
    """Count the real drinks (rows) and what the model found (columns).

    The last column counts the missed drinks. The last row counts the boxes found
    where there is no drink.
    """
    nothing = len(CLASS_NAMES)
    matrix = np.zeros((nothing + 1, nothing + 1), dtype=int)
    for image, real_boxes, real_labels in read_images(folder):
        boxes, labels, confidences = model.predict(image)
        sure = np.flatnonzero(confidences >= CONFIDENCE)
        sure = sure[np.argsort(-confidences[sure])]
        overlaps = box_iou(
            torch.as_tensor(boxes[sure], dtype=torch.float32).reshape(-1, 4),
            torch.as_tensor(real_boxes, dtype=torch.float32).reshape(-1, 4),
        ).numpy()
        free = np.ones(len(real_labels), dtype=bool)
        # The most confident box chooses first, and a drink is found only once.
        for label, overlap in zip(labels[sure], overlaps):
            overlap = np.where(free, overlap, 0)
            if overlap.max(initial=0) >= IOU:
                real = overlap.argmax()
                free[real] = False
                matrix[real_labels[real], label] += 1
            else:
                matrix[nothing, label] += 1
        for label in real_labels[free]:
            matrix[label, nothing] += 1
    return matrix


def read_images(folder: Path) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return each RGB image of a prepared folder, with its real boxes and labels."""
    paths = sorted((folder / "images").iterdir())
    if not paths:
        raise ValueError(f"No images in {folder}")
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise OSError(f"Cannot read {path}")
        size = image.shape[0]  # the prepared images are square
        labels = folder / "labels" / f"{path.stem}.txt"
        yield cv2.cvtColor(image, cv2.COLOR_BGR2RGB), *read_labels(labels, size, size)


def to_tensors(boxes: np.ndarray, labels: np.ndarray, scale: float) -> dict:
    """Return the resized boxes and their labels in the format of torchmetrics."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4) * scale
    return {
        "boxes": torch.as_tensor(boxes, dtype=torch.float32),
        "labels": torch.as_tensor(labels, dtype=torch.int64),
    }
