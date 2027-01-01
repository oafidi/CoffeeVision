import csv

import cv2
import numpy as np
import pytest

from src.data.find_similar import ColourHistogram, SimilarPairFinder


@pytest.fixture
def method():
    return ColourHistogram()


def make_image(folder, name, color):
    image = np.full((32, 32, 3), color, dtype=np.uint8)
    assert cv2.imwrite(str(folder / f"{name}.png"), image)


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "dataset"
    images = root / "images"
    images.mkdir(parents=True)
    make_image(images, "a", (0, 0, 255))
    make_image(images, "b", (0, 0, 255))
    make_image(images, "c", (255, 0, 0))
    return root


def read_pairs(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_identical_and_different_images(dataset, tmp_path, method):
    output = tmp_path / "pairs.csv"
    count = SimilarPairFinder(method).run(dataset, output)
    pairs = read_pairs(output)
    assert count == 1
    assert len(pairs) == 1
    assert pairs[0]["image_a"] == "a"
    assert pairs[0]["image_b"] == "b"
    assert float(pairs[0]["score"]) == pytest.approx(1.0)


def test_missing_folder_has_clear_error(tmp_path, method):
    with pytest.raises(ValueError, match="Missing image directory"):
        SimilarPairFinder(method).run(tmp_path / "missing", tmp_path / "pairs.csv")
    assert not (tmp_path / "pairs.csv").exists()


def test_broken_image_preserves_existing_output(dataset, tmp_path, method):
    (dataset / "images/broken.png").write_bytes(b"not an image")
    output = tmp_path / "pairs.csv"
    output.write_text("previous result", encoding="utf-8")
    with pytest.raises(ValueError, match="Cannot read image"):
        SimilarPairFinder(method).run(dataset, output)
    assert output.read_text(encoding="utf-8") == "previous result"


def test_repeatable_results_and_unchanged_images(dataset, tmp_path, method):
    before = {p.name: p.read_bytes() for p in (dataset / "images").iterdir()}
    finder = SimilarPairFinder(method)
    first, second = tmp_path / "first.csv", tmp_path / "second.csv"
    assert finder.run(dataset, first) == finder.run(dataset, second)
    assert first.read_bytes() == second.read_bytes()
    assert before == {p.name: p.read_bytes() for p in (dataset / "images").iterdir()}


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan")])
def test_invalid_threshold_is_rejected(threshold, method):
    with pytest.raises(ValueError, match="Threshold"):
        SimilarPairFinder(method, threshold)


def test_output_cannot_modify_dataset(dataset, method):
    with pytest.raises(ValueError, match="outside the dataset"):
        SimilarPairFinder(method).run(dataset, dataset / "pairs.csv")


def test_histogram_ignores_position_but_not_colour(method):
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[:, :32] = (0, 0, 255)
    moved = image[:, ::-1]
    other = image.copy()
    other[:, :32] = (255, 0, 0)
    described = method.describe(image)
    assert method.compare(described, method.describe(moved)) == pytest.approx(1.0)
    assert method.compare(described, method.describe(other)) < 0.5
