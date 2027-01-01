"""Score a model on prepared images, with the same code for every model."""

import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torchmetrics.detection import MeanAveragePrecision

from .augment import CLASS_NAMES
from .dataset import read_labels
from .models import Detector

REFERENCE = 640  # all boxes are measured at this size, so "small" is always the same


def evaluate(model: Detector, folder: Path) -> dict[str, float]:
    """Return the scores of a model on a prepared folder, for example dataset/valid.

    A score that cannot be calculated is left out, for example the AP of a class
    that is not in the images.
    """
    paths = sorted((folder / "images").iterdir())
    if not paths:
        raise ValueError(f"No images in {folder}")

    metric = MeanAveragePrecision(class_metrics=True)
    times = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise OSError(f"Cannot read {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        size = image.shape[0]  # the prepared images are square
        real_boxes, real_labels = read_labels(
            folder / "labels" / f"{path.stem}.txt", size, size
        )

        start = time.perf_counter()
        boxes, labels, confidences = model.predict(image)
        times.append(time.perf_counter() - start)

        scale = REFERENCE / size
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


def to_tensors(boxes: np.ndarray, labels: np.ndarray, scale: float) -> dict:
    """Return the resized boxes and their labels in the format of torchmetrics."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4) * scale
    return {
        "boxes": torch.as_tensor(boxes, dtype=torch.float32),
        "labels": torch.as_tensor(labels, dtype=torch.int64),
    }
