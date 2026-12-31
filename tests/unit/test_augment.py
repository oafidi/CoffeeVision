from pathlib import Path

import numpy as np
import pytest
import yaml

from src.training.augment import CopyPaste, augment, build_transforms


def config():
    return yaml.safe_load(Path("configs/config.yaml").read_text(encoding="utf-8"))


def sample():
    image = np.full((100, 120, 3), 100, dtype=np.uint8)
    boxes = np.array([[45, 40, 65, 60]], dtype=np.float32)
    labels = np.array([1])
    return image, boxes, labels


def test_empty_images_work():
    image = sample()[0]
    boxes, labels = np.empty((0, 4)), np.empty(0, dtype=int)
    result, b, l = augment(image, boxes, labels, build_transforms(config(), seed=42))
    assert result.shape == image.shape
    assert b.shape == (0, 4) and l.shape == (0,)
    result, b, l = CopyPaste(["juice"], 1, 2, 0.5, [1, 1], seed=42).apply(
        image, boxes, labels, []
    )
    np.testing.assert_array_equal(result, image)
    assert len(b) == len(l) == 0


def test_photometric_keeps_boxes():
    image, boxes, labels = sample()
    cfg = config()
    cfg["augmentation"] = ["photometric"]
    _, actual, actual_labels = augment(
        image, boxes, labels, build_transforms(cfg, seed=42)
    )
    np.testing.assert_allclose(actual, boxes, atol=1e-5)
    np.testing.assert_array_equal(actual_labels, labels)


def test_copy_paste_allowed_nearby_nonoverlapping_and_repeatable():
    image, boxes, labels = sample()
    objects = [
        (np.full((20, 20, 3), 220, np.uint8), 2),
        (np.full((20, 20, 3), 180, np.uint8), 4),
    ]

    def run():
        return CopyPaste(["juice"], 1, 2, 0.5, [1, 1], seed=42).apply(
            image, boxes, labels, objects
        )

    first, second = run(), run()
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)
    _, result, classes = first
    assert len(result) > 1
    assert set(classes[1:]) == {2}
    for i, box in enumerate(result[1:], 1):
        assert 0 <= box[0] < box[2] <= image.shape[1]
        assert 0 <= box[1] < box[3] <= image.shape[0]
        assert any(
            abs(box[3] - other[3]) <= 1
            and 5
            <= max(box[0] - other[2], other[0] - box[2])
            <= 0.5 * (other[2] - other[0])
            for other in result[:i]
        )
        for other in result[:i]:
            assert (
                box[2] <= other[0] - 5
                or box[0] >= other[2] + 5
                or box[3] <= other[1] - 5
                or box[1] >= other[3] + 5
            )


def test_invalid_boxes_rejected():
    image, boxes, labels = sample()
    with pytest.raises(ValueError, match="one label"):
        augment(image, boxes, [], build_transforms(config()))
    boxes[0, 2] = 121
    with pytest.raises(ValueError, match="inside"):
        augment(image, boxes, labels, build_transforms(config()))
