from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.training import evaluate as module
from src.training.dataset import write_labels
from src.training.evaluate import confusion_matrix, evaluate

COFFEE, TEA = 1, 3
# Boxes in a 640 image: one big coffee and one small tea, then one big coffee.
REAL = [
    ([[100, 100, 200, 220], [300, 300, 324, 324]], [COFFEE, TEA]),
    ([[50, 60, 150, 200]], [COFFEE]),
]
NOTHING = ([], [])


class FakeModel:
    """Gives prepared answers, in the order of the images."""

    def __init__(self, answers, size=640):
        self.answers, self.size = iter(answers), size

    def predict(self, image):
        assert image.shape == (self.size, self.size, 3)
        boxes, labels = next(self.answers)
        boxes = np.array(boxes, dtype=float).reshape(-1, 4) * self.size / 640
        return boxes, np.array(labels, dtype=int), np.full(len(labels), 0.9)


def prepared(folder, real=REAL, size=640):
    """Save black images with these drinks, like TrainingDataset does."""
    for name in ("images", "labels"):
        (folder / name).mkdir(parents=True)
    for i, (boxes, labels) in enumerate(real):
        image = np.zeros((size, size, 3), dtype=np.uint8)
        cv2.imwrite(str(folder / f"images/image_{i}.jpg"), image)
        boxes = np.array(boxes, dtype=float).reshape(-1, 4) * size / 640
        write_labels(folder / f"labels/image_{i}.txt", boxes, labels, size)
    return folder


def without_time(scores):
    return {name: score for name, score in scores.items() if name != "ms_per_image"}


def test_perfect_predictions_give_1(tmp_path):
    scores = evaluate(FakeModel(REAL), prepared(tmp_path))
    names = ["mAP50-95", "mAP50", "mAP_small", "AP_coffee", "AP_tea"]
    assert without_time(scores) == pytest.approx(dict.fromkeys(names, 1))
    assert all(type(score) is float for score in scores.values())


def test_no_predictions_give_0(tmp_path):
    scores = evaluate(FakeModel([NOTHING, NOTHING]), prepared(tmp_path))
    names = ["mAP50-95", "mAP50", "mAP_small", "AP_coffee", "AP_tea"]
    assert without_time(scores) == dict.fromkeys(names, 0)


def test_wrong_class_lowers_the_score(tmp_path):
    answers = [(REAL[0][0], [COFFEE, COFFEE]), REAL[1]]
    scores = evaluate(FakeModel(answers), prepared(tmp_path))
    assert scores["mAP50-95"] < 1
    assert scores["AP_tea"] == 0


def test_less_precise_box_lowers_the_main_score_only(tmp_path):
    answers = [REAL[0], ([[50, 60, 150, 180]], [COFFEE])]  # IoU of 0.86
    scores = evaluate(FakeModel(answers), prepared(tmp_path))
    assert scores["mAP50"] == pytest.approx(1)
    assert scores["mAP50-95"] < 1


def test_same_boxes_at_640_and_960_give_the_same_scores(tmp_path):
    # The tea is 24 pixels wide at 640, but 36 at 960: it must stay small.
    answers = [
        ([[100, 100, 200, 200], [300, 300, 324, 318]], [COFFEE, TEA]),
        REAL[1],
    ]
    small, large = (
        evaluate(FakeModel(answers, size), prepared(tmp_path / str(size), size=size))
        for size in (640, 960)
    )
    assert 0 < small["mAP_small"] < 1
    assert without_time(small) == pytest.approx(without_time(large))


def test_scores_that_cannot_be_calculated_are_left_out(tmp_path):
    real = [REAL[1], NOTHING]  # no small drink, and only one class
    answers = [REAL[1], ([[10, 10, 90, 90]], [TEA])]  # a tea that does not exist
    scores = evaluate(FakeModel(answers), prepared(tmp_path, real))
    assert set(without_time(scores)) == {"mAP50-95", "mAP50", "AP_coffee"}


def test_first_image_is_not_in_the_time(tmp_path, monkeypatch):
    clock = SimpleNamespace(now=0.0)
    clock.perf_counter = lambda: clock.now
    monkeypatch.setattr(module, "time", clock)
    seconds = iter([5, 0.01, 0.03])

    class SlowModel(FakeModel):
        def predict(self, image):
            clock.now += next(seconds)
            return super().predict(image)

    real = [*REAL, NOTHING]
    scores = evaluate(SlowModel(real), prepared(tmp_path, real))
    assert scores["ms_per_image"] == pytest.approx(20)


def test_confusion_matrix_counts_each_kind_of_mistake(tmp_path):
    big, small = REAL[0][0]
    answers = [
        # The coffee is found twice, and the tea is found as a coffee.
        ([big, big, small], [COFFEE, COFFEE, COFFEE]),
        NOTHING,  # the second coffee is missed
    ]
    matrix = confusion_matrix(FakeModel(answers), prepared(tmp_path))
    nothing = 5
    expected = np.zeros((6, 6), dtype=int)
    expected[COFFEE, COFFEE] = 1
    expected[nothing, COFFEE] = 1
    expected[TEA, COFFEE] = 1
    expected[COFFEE, nothing] = 1
    assert matrix.tolist() == expected.tolist()


def test_confusion_matrix_ignores_weak_predictions(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "CONFIDENCE", 0.95)  # the fake model gives 0.9
    matrix = confusion_matrix(FakeModel(REAL), prepared(tmp_path))
    assert matrix[:, 5].tolist() == [0, 2, 0, 1, 0, 0]
    assert matrix.sum() == 3


def test_folder_without_images_stops(tmp_path):
    with pytest.raises(ValueError, match="No images"):
        evaluate(FakeModel([]), prepared(tmp_path, []))
