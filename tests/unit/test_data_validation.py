import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from src.data.validate import main, validate_dataset

ROW = "3 0.5 0.5 0.2 0.4"


def pair(root, name="cup", row=ROW):
    image = root / "images" / f"{name}.png"
    label = root / "labels" / f"{name}.txt"
    image.parent.mkdir(parents=True, exist_ok=True)
    label.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 6), color="blue").save(image)
    label.write_text(row, encoding="utf-8")
    return image, label


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "dataset"
    pair(root)
    (root / "classes.yaml").write_text("names: {3: cup, 7: glass}\n")
    return root


def test_positive_and_negative_samples(dataset):
    pair(dataset, "empty", "")
    pair(dataset, "whitespace", "\n  \n")
    pair(dataset, "edge", "7 .5 .5 1 1")
    report = validate_dataset(dataset)
    assert report["status"] == "passed"
    assert report["summary"]["valid_images"] == 4
    assert report["summary"]["valid_annotation_files"] == 4
    assert report["error_counts"] == {}
    assert report["errors"] == []


@pytest.mark.parametrize("validation", ["val", "valid", "validation"])
def test_splits_have_independent_names(tmp_path, validation):
    for split in ("train", validation, "test"):
        pair(tmp_path / split, row="0 .5 .5 .1 .2")
    (tmp_path / "data.yaml").write_text(
        f"names: [cup]\nnc: 1\ntrain: train/images\nval: {validation}/images\ntest: test/images\n"
    )
    assert validate_dataset(tmp_path)["summary"]["valid_images"] == 3
    (tmp_path / "test/labels/cup.txt").unlink()
    result = validate_dataset(tmp_path)
    assert result["errors"][0]["file"] == "test/images/cup.png"
    assert result["summary"]["invalid_images"] == 1


def test_nested_split_folders(dataset):
    pair(dataset, "train/sample")
    pair(dataset, "val/sample")
    pair(dataset, "test/sample")
    (dataset / "labels/train/sample.txt").unlink()
    report = validate_dataset(dataset)
    assert report["summary"]["valid_images"] == 3
    assert report["errors"][0]["file"] == "images/train/sample.png"


def test_empty_nested_split_and_missing_label_directory(tmp_path):
    (tmp_path / "data.yaml").write_text(
        "names: [cup]\ntrain: images/train\nval: images/val\n"
    )
    pair(tmp_path, "train/cup", "0 .5 .5 .1 .1")
    (tmp_path / "images/val").mkdir()
    report = validate_dataset(tmp_path)
    assert report["status"] == "failed"
    assert {(error["file"], error["type"]) for error in report["errors"]} == {
        ("images/val", "empty_dataset"),
        ("labels/val", "missing_directory"),
    }


@pytest.mark.parametrize(
    ("row", "category"),
    [
        ("3 .5 .5 1", "invalid_row_format"),
        ("3 .5 .5 .1 .1 4", "invalid_row_format"),
        ("4 .5 .5 .1 .1", "invalid_class_id"),
        ("-1 .5 .5 .1 .1", "invalid_class_id"),
        ("3.2 .5 .5 .1 .1", "invalid_class_id"),
        ("3.0 .5 .5 .1 .1", "invalid_class_id"),
        ("tea .5 .5 .1 .1", "non_numeric_value"),
        ("3 not-a-number .5 .1 .1", "non_numeric_value"),
        ("NaN .5 .5 .1 .1", "non_finite_value"),
        ("3 .5 inf .1 .1", "non_finite_value"),
        ("3 .5 .5 -Infinity .1", "non_finite_value"),
        ("3 .5 .5 0 .1", "invalid_box_dimensions"),
        ("3 .5 .5 .1 -.2", "invalid_box_dimensions"),
        ("3 1.1 .5 .1 .1", "invalid_coordinates"),
        ("3 .5 -.1 .1 .1", "invalid_coordinates"),
        ("3 .5 .5 1.2 .1", "invalid_coordinates"),
        ("3 .05 .5 .2 .1", "box_out_of_bounds"),
        ("3 .95 .5 .2 .1", "box_out_of_bounds"),
        ("3 .5 .05 .1 .2", "box_out_of_bounds"),
        ("3 .5 .95 .1 .2", "box_out_of_bounds"),
        ("3 .50 .50 .20 .40", "duplicate_annotation"),
    ],
)
def test_bad_rows_invalidate_their_image(dataset, row, category):
    pair(dataset, row=f"{ROW}\n\n{row}\n")
    result = validate_dataset(dataset)
    assert result["status"] == "failed"
    assert result["error_counts"][category] == 1
    assert result["summary"]["invalid_images"] == 1
    assert result["summary"]["invalid_annotation_files"] == 1
    for error in result["errors"]:
        assert error["line"] == 3
        assert error["file"] == "labels/cup.txt"
        assert error["image_id"] == "cup"
        assert error["message"]


def test_configurable_edge_tolerance(dataset):
    pair(dataset, row="3 .5 .0999999 .2 .2")
    assert validate_dataset(dataset)["status"] == "passed"
    assert validate_dataset(dataset, tolerance=0)["error_counts"] == {
        "box_out_of_bounds": 1
    }


def test_missing_orphan_and_ambiguous_pairs(dataset):
    _, label = pair(dataset, "another")
    label.rename(label.with_name("other.txt"))
    Image.new("RGB", (4, 5)).save(dataset / "images/cup.jpg")
    result = validate_dataset(dataset)
    assert result["error_counts"] == {
        "missing_annotation": 1,
        "orphan_annotation": 1,
        "ambiguous_match": 1,
    }
    assert result["summary"]["invalid_images"] == 3
    assert result["summary"]["invalid_annotation_files"] == 2


def test_all_bad_files_and_lines_are_reported(dataset):
    pair(dataset, "good")
    broken, _ = pair(dataset, "broken", row="3 1\n9 .5 .5 .1 .1")
    broken.write_bytes(b"not a picture")
    empty, _ = pair(dataset, "empty")
    empty.write_bytes(b"")
    bad_type, _ = pair(dataset, "unsupported")
    bad_type.rename(bad_type.with_suffix(".xyz"))
    _, label = pair(dataset, "encoding")
    label.write_bytes(b"\xff")
    result = validate_dataset(dataset)
    assert result["error_counts"] == {
        "corrupted_image": 1,
        "invalid_row_format": 1,
        "invalid_class_id": 1,
        "empty_image": 1,
        "unsupported_image_format": 1,
        "unreadable_annotation": 1,
    }
    assert result["summary"]["total_errors"] == 6
    assert result["summary"]["valid_images"] == 2
    assert result["summary"]["invalid_images"] == 4
    assert result["summary"]["invalid_annotation_files"] == 2


def test_truncated_jpeg_requires_decoding(dataset):
    image, _ = pair(dataset, "partial")
    jpeg = image.with_suffix(".jpg")
    Image.new("RGB", (32, 32)).save(jpeg)
    image.unlink()
    jpeg.write_bytes(jpeg.read_bytes()[:-8])
    assert validate_dataset(dataset)["error_counts"] == {"corrupted_image": 1}


def test_unexpected_decoder_error_does_not_stop_checks(dataset, monkeypatch):
    image, _ = pair(dataset, "damaged")
    image.rename(image.with_suffix(".tif"))
    pair(dataset, "later", "9 .5 .5 .1 .1")
    real_open = Image.open

    def fail_on_tiff(path):
        if path.suffix == ".tif":
            raise TypeError("'bytes' object cannot be interpreted as an integer")
        return real_open(path)

    monkeypatch.setattr(Image, "open", fail_on_tiff)
    result = validate_dataset(dataset)
    assert result["error_counts"] == {"corrupted_image": 1, "invalid_class_id": 1}
    assert result["summary"]["valid_images"] == 1


def test_extension_must_match_image_format(dataset):
    png = dataset / "images/cup.png"
    png.rename(png.with_suffix(".jpg"))
    assert validate_dataset(dataset)["error_counts"] == {"unsupported_image_format": 1}


def test_empty_split_and_missing_labels(tmp_path):
    (tmp_path / "data.yaml").write_text("names: {3: cup}")
    pair(tmp_path / "train")
    (tmp_path / "test/images").mkdir(parents=True)
    result = validate_dataset(tmp_path)
    assert result["error_counts"] == {"empty_dataset": 1, "missing_directory": 1}
    assert result["summary"]["valid_images"] == 1


def test_two_splits_cannot_share_a_label(tmp_path):
    (tmp_path / "classes.yaml").write_text("names: {3: cup}")
    _, train_label = pair(tmp_path / "train")
    val_image, _ = pair(tmp_path / "val")
    train_label.unlink()
    val_image.unlink()
    counts = validate_dataset(tmp_path)["error_counts"]
    assert counts == {
        "missing_annotation": 1,
        "orphan_annotation": 1,
        "empty_dataset": 1,
    }


@pytest.mark.parametrize(
    "config", ["names: []", "names: [", "names: {-1: cup}", "names: [x]\nnc: 2"]
)
def test_bad_config_does_not_stop_checks(dataset, config):
    (dataset / "classes.yaml").write_text(config)
    pair(dataset, row="3 .5 .5 .2 0")
    errors = validate_dataset(dataset)["error_counts"]
    assert errors["invalid_config"] == errors["invalid_box_dimensions"] == 1


def test_missing_structure(tmp_path):
    assert validate_dataset(tmp_path / "missing")["error_counts"] == {
        "missing_dataset": 1
    }
    assert validate_dataset(tmp_path)["error_counts"] == {
        "missing_config": 1,
        "missing_directory": 2,
    }
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    assert validate_dataset(tmp_path)["error_counts"]["empty_dataset"] == 1


def test_missing_configured_split(dataset):
    (dataset / "classes.yaml").write_text("names: {3: cup}\ntest: test/images")
    assert validate_dataset(dataset)["error_counts"] == {"missing_split": 1}


@pytest.mark.parametrize("invalid", [True, False])
def test_cli_reports_and_preserves_files(dataset, tmp_path, invalid):
    if invalid:
        pair(dataset, "bad", "3 .1")
    output = tmp_path / "reports/result.json"

    def snapshot():
        return {p: p.read_bytes() for p in dataset.rglob("*") if p.is_file()}

    before = snapshot()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.data.validate",
            "--dataset",
            str(dataset),
            "--output",
            str(output),
        ],
        cwd=Path(__file__).resolve().parents[2],
        check=False,
        capture_output=True,
    )
    assert result.returncode == int(invalid)
    assert json.loads(output.read_text(encoding="utf-8")) == validate_dataset(dataset)
    assert snapshot() == before


def test_execution_error_and_output_protection(dataset, tmp_path):
    image = dataset / "images/cup.png"
    original = image.read_bytes()
    assert main(["--dataset", str(dataset), "--output", str(image)]) == 2
    assert image.read_bytes() == original
    blocked = tmp_path / "file"
    blocked.touch()
    assert main(["--dataset", str(dataset), "--output", str(blocked / "out.json")]) == 2


def test_unexpected_error_returns_two(dataset, tmp_path, monkeypatch):
    def fail(*args):
        raise RuntimeError("Unexpected failure")

    monkeypatch.setattr("src.data.validate.validate_dataset", fail)
    assert (
        main(["--dataset", str(dataset), "--output", str(tmp_path / "out.json")]) == 2
    )
