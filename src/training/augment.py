"""Augment RGB training images with pixel-space xyxy boxes."""

import albumentations as A
import cv2
import numpy as np

CLASS_NAMES = ("caffellatte", "coffee", "juice", "tea", "water")


def validate_inputs(image, boxes, labels):
    """Return arrays and reject mismatched or out-of-image annotations."""
    image = np.asarray(image)
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an RGB uint8 image")
    if len(boxes) != len(labels):
        raise ValueError("Each box must have one label")
    h, w = image.shape[:2]
    if not np.isfinite(boxes).all() or np.any(boxes < 0):
        raise ValueError("Invalid box coordinates")
    if np.any(boxes[:, 2] > w) or np.any(boxes[:, 3] > h):
        raise ValueError("Boxes must be inside the image")
    if np.any(boxes[:, 2:] <= boxes[:, :2]):
        raise ValueError("Boxes must have positive size")
    if np.any((labels < 0) | (labels >= len(CLASS_NAMES))):
        raise ValueError("Unknown class ID")
    return image, boxes, labels


class Geometric:
    def __init__(self, flip, move, zoom, rotation):
        self.flip, self.move, self.zoom, self.rotation = flip, move, zoom, rotation

    def transforms(self):
        return [
            A.HorizontalFlip(p=self.flip),
            A.Affine(
                scale=tuple(self.zoom),
                translate_percent=(-self.move, self.move),
                rotate=(-self.rotation, self.rotation),
                border_mode=cv2.BORDER_CONSTANT,
                p=1,
            ),
        ]


class Photometric:
    def __init__(self, brightness, contrast, hue):
        self.brightness, self.contrast, self.hue = brightness, contrast, hue

    def transforms(self):
        return [
            A.ColorJitter(
                brightness=self.brightness,
                contrast=self.contrast,
                saturation=0,
                hue=self.hue,
                p=1,
            )
        ]


def build_transforms(config, seed=None):
    """Build training-time transforms. Copy-paste is applied separately."""
    selected = config.get("augmentation", [])
    settings = config["augmentations"]
    transforms = []
    for name, cls in (("geometric", Geometric), ("photometric", Photometric)):
        if name in selected:
            transforms.extend(cls(**settings[name]).transforms())
    return A.Compose(
        transforms,
        bbox_params=A.BboxParams(
            format="pascal_voc", label_fields=["labels"], min_visibility=0.30
        ),
        seed=seed,
    )


def augment(image, boxes, labels, transforms):
    """Apply geometric and photometric transforms to an image and its boxes."""
    image, boxes, labels = validate_inputs(image, boxes, labels)
    result = transforms(image=image, bboxes=boxes.tolist(), labels=labels.tolist())
    return (
        result["image"],
        np.asarray(result["bboxes"], dtype=np.float32).reshape(-1, 4),
        np.asarray(result["labels"], dtype=np.int64).reshape(-1),
    )


class CopyPaste:
    """Paste allowed training crops beside existing drinks without overlap."""

    def __init__(self, classes, probability, max_objects, distance, size, seed=None):
        unknown = set(classes) - set(CLASS_NAMES)
        if unknown:
            raise ValueError(f"Unknown copy-paste classes: {sorted(unknown)}")
        if not 0 <= probability <= 1 or max_objects < 0 or distance < 0:
            raise ValueError("Invalid copy-paste settings")
        if len(size) != 2 or not 0 < size[0] <= size[1]:
            raise ValueError("Invalid size range")
        self.classes = {CLASS_NAMES.index(name) for name in classes}
        self.probability, self.max_objects = probability, max_objects
        self.distance, self.size = distance, size
        self.rng = np.random.default_rng(seed)

    def apply(self, image, boxes, labels, objects):
        image, boxes, labels = validate_inputs(image, boxes, labels)
        image, boxes, labels = image.copy(), boxes.copy(), labels.copy()
        if not len(boxes) or self.rng.random() >= self.probability:
            return image, boxes, labels
        crops = [
            (crop, int(label)) for crop, label in objects if int(label) in self.classes
        ]
        if not crops:
            return image, boxes, labels
        height, width = image.shape[:2]
        for _ in range(self.max_objects):
            for _ in range(10):
                crop, label = crops[int(self.rng.integers(len(crops)))]
                crop = np.asarray(crop)
                if crop.ndim != 3 or crop.shape[2] != 3 or min(crop.shape[:2]) < 1:
                    continue
                anchor = boxes[int(self.rng.integers(len(boxes)))]
                ax1, ay1, ax2, ay2 = anchor
                target_h = round((ay2 - ay1) * self.rng.uniform(*self.size))
                scale = target_h / crop.shape[0]
                if not 0 < scale <= 1.5:
                    continue
                target_w = round(crop.shape[1] * scale)
                gap_max = int(self.distance * (ax2 - ax1))
                if target_w < 1 or target_h < 1 or gap_max < 5:
                    continue
                gap = int(self.rng.integers(5, gap_max + 1))
                x = (
                    round(ax2) + gap
                    if self.rng.random() < 0.5
                    else round(ax1) - gap - target_w
                )
                bottom = round(ay2)
                y = bottom - target_h
                candidate = np.array([x, y, x + target_w, bottom], dtype=np.float32)
                if x < 0 or y < 0 or candidate[2] > width or bottom > height:
                    continue
                # Require at least five pixels of clearance on one axis.
                overlaps = (
                    (candidate[0] < boxes[:, 2] + 5)
                    & (candidate[2] > boxes[:, 0] - 5)
                    & (candidate[1] < boxes[:, 3] + 5)
                    & (candidate[3] > boxes[:, 1] - 5)
                )
                if overlaps.any():
                    continue
                resized = cv2.resize(crop, (target_w, target_h)).astype(np.float32)
                yy, xx = np.mgrid[:target_h, :target_w]
                edge = np.minimum.reduce([xx + 1, yy + 1, target_w - xx, target_h - yy])
                alpha = np.clip(edge / max(1, min(target_h, target_w) * 0.08), 0, 1)[
                    ..., None
                ]
                region = image[y:bottom, x : x + target_w].astype(np.float32)
                image[y:bottom, x : x + target_w] = np.rint(
                    alpha * resized + (1 - alpha) * region
                ).astype(np.uint8)
                boxes = np.vstack((boxes, candidate))
                labels = np.append(labels, label)
                break
        return image, boxes, labels
