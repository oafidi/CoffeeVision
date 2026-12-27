import json
from pathlib import Path

import pytest
from PIL import Image

from src.data.clean import clean_dataset, clean_rows
from src.data.validate import validate_dataset


@pytest.fixture
def raw(tmp_path):
    root = tmp_path / "raw"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    (root / "classes.yaml").write_text(
        "names: {0: coffee, 1: water}\n", encoding="utf-8"
    )
    return root


def pair(raw: Path, name: str, text: str | None):
    Image.new("RGB", (32, 24), "white").save(raw / "images" / f"{name}.png")
    if text is not None:
        (raw / "labels" / f"{name}.txt").write_text(text, encoding="utf-8")


def save_validation(raw, path):
    path.write_text(json.dumps(validate_dataset(raw)), encoding="utf-8")


def test_clean_copy_and_report(raw, tmp_path):
    pair(raw, "a", "0 .5 .1 .2 .2001\n0 .5 .1 .2 .2001\n")
    pair(raw, "b", "")
    pair(raw, "c", None)
    pair(raw, "d", "9 .5 .5 .2 .2\n")
    (raw / "images/broken.jpg").write_bytes(b"bad")
    (raw / "labels/broken.txt").write_text("0 .5 .5 .2 .2", encoding="utf-8")
    (raw / "labels/orphan.txt").write_text("", encoding="utf-8")
    before = {p.relative_to(raw): p.read_bytes() for p in raw.rglob("*") if p.is_file()}
    validation = tmp_path / "validation.json"
    save_validation(raw, validation)
    corrections = tmp_path / "corrections.yaml"
    corrections.write_text('annotations:\n  d: ["1 .5 .5 .2 .2"]\n', encoding="utf-8")
    output = tmp_path / "cleaned"
    report_path = tmp_path / "report.json"
    report = clean_dataset(raw, validation, output, report_path, corrections)
    assert report["summary"]["total_images_after"] == 3
    assert report["summary"]["excluded_images"] == 2
    assert report["operation_counts"]["small_box_out_of_bounds"] == 1
    assert report["operation_counts"]["duplicate_annotation"] == 1
    assert report["operation_counts"]["orphan_annotation"] == 1
    assert (output / "labels/b.txt").read_text() == ""
    assert validate_dataset(output)["status"] == "passed"
    assert before == {
        p.relative_to(raw): p.read_bytes() for p in raw.rglob("*") if p.is_file()
    }
    assert (
        json.loads(report_path.read_text(encoding="utf-8"))["summary"]
        == report["summary"]
    )
    with pytest.raises(ValueError, match="new directory"):
        clean_dataset(raw, validation, output, report_path)


def test_large_or_invalid_boxes_require_review():
    assert clean_rows("0 .5 .1 .2 .5", {0}, "a")[0] is None
    assert clean_rows("7 .5 .5 .1 .1", {0}, "a")[0] is None
    assert clean_rows("0 nan .5 .1 .1", {0}, "a")[0] is None


def test_stale_report_and_output_inside_raw(raw, tmp_path):
    pair(raw, "a", "0 .5 .5 .2 .2")
    validation = tmp_path / "validation.json"
    save_validation(raw, validation)
    (raw / "labels/a.txt").write_text("9 .5 .5 .2 .2", encoding="utf-8")
    with pytest.raises(ValueError, match="stale"):
        clean_dataset(raw, validation, tmp_path / "cleaned", tmp_path / "report.json")
    with pytest.raises(ValueError, match="outside the input"):
        clean_dataset(raw, validation, raw / "cleaned", tmp_path / "report.json")
