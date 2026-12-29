import json
from pathlib import Path

import pytest
from PIL import Image

from src.data.clean import DatasetCleaner, main
from src.data.validate import Validator

VALID = "0 .5 .5 .2 .2\n"


@pytest.fixture
def raw(tmp_path):
    root = tmp_path / "raw"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    (root / "classes.yaml").write_text(
        "names: {0: coffee, 1: water}\n", encoding="utf-8"
    )
    return root


@pytest.fixture
def clean(raw, tmp_path):
    """Clean the raw dataset into tmp_path/cleaned."""

    def run():
        return DatasetCleaner(raw, tmp_path / "cleaned", tmp_path / "report.json").run()

    return run


def pair(raw: Path, name: str, text: str | None, suffix: str = ".png"):
    Image.new("RGB", (32, 24), "white").save(raw / "images" / f"{name}{suffix}")
    if text is not None:
        (raw / "labels" / f"{name}.txt").write_text(text, encoding="utf-8")


def snapshot(root: Path) -> dict[Path, bytes]:
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_clean_copy_and_report(raw, clean, tmp_path):
    pair(raw, "a", "0 .5 .1 .2 .2001\n0 .5 .1 .2 .2001\n")
    pair(raw, "b", "")
    pair(raw, "c", None)
    pair(raw, "d", "1 .5 .5 .2 .2\n")
    (raw / "images/broken.jpg").write_bytes(b"bad")
    (raw / "labels/broken.txt").write_text(VALID, encoding="utf-8")
    (raw / "labels/orphan.txt").write_text("", encoding="utf-8")
    before = snapshot(raw)

    report = clean()

    output = tmp_path / "cleaned"
    assert report["summary"] == {
        "total_images_before": 5,
        "total_images_after": 3,
        "excluded_images": 2,
        "corrected_annotation_files": 1,
    }
    assert report["operation_counts"] == {
        "corrupted_image": 1,
        "duplicate_annotation": 1,
        "missing_annotation": 1,
        "orphan_annotation": 1,
        "small_box_out_of_bounds": 1,
    }
    assert report["class_distribution_after"] == {"0": 1, "1": 1}
    assert report["errors_before"]
    assert (output / "labels/b.txt").read_text() == ""
    assert Validator(output).check()["status"] == "passed"
    assert snapshot(raw) == before
    assert json.loads((tmp_path / "report.json").read_text("utf-8")) == report


@pytest.mark.parametrize(
    "bad_row", ["0 .5 .1 .2 .5", "7 .5 .5 .1 .1", "0 nan .5 .1 .1", "0 .5 .5"]
)
def test_unsafe_box_excludes_the_whole_image(raw, clean, bad_row):
    pair(raw, "good", VALID)
    pair(raw, "bad", f"0 .5 .1 .2 .2001\n{bad_row}\n")
    report = clean()
    assert report["summary"]["total_images_after"] == 1
    # The fix on the first row is not reported, because the image is excluded.
    assert report["operation_counts"] == {"annotation_requires_manual_review": 1}


def test_two_images_with_the_same_name_are_excluded(raw, clean):
    pair(raw, "good", VALID)
    pair(raw, "twin", VALID)
    pair(raw, "twin", VALID, suffix=".jpg")
    report = clean()
    assert report["summary"]["excluded_images"] == 2
    assert report["operation_counts"] == {"ambiguous_match": 1}


def test_box_center_outside_the_image_is_not_clipped(raw, clean):
    pair(raw, "good", VALID)
    pair(raw, "bad", "0 1.00001 .5 .1 .1")
    report = clean()
    assert report["summary"]["total_images_after"] == 1
    assert report["operation_counts"] == {"annotation_requires_manual_review": 1}


def test_unreadable_label_excludes_the_image(raw, clean, tmp_path):
    pair(raw, "good", VALID)
    pair(raw, "bad", VALID)
    (raw / "labels/bad.txt").write_bytes(b"\xff")
    report = clean()
    assert report["operations"] == [
        {
            "image_id": "bad",
            "action": "exclude_image",
            "reason": "unreadable_annotation",
        }
    ]
    assert not (tmp_path / "cleaned/images/bad.png").exists()


def test_file_that_is_not_a_label_is_left_out(raw, clean, tmp_path):
    pair(raw, "a", VALID)
    (raw / "labels/a.json").write_text("{}", encoding="utf-8")
    report = clean()
    assert report["operation_counts"] == {"invalid_annotation_filename": 1}
    assert report["operations"][0]["file"] == "a.json"
    labels = (tmp_path / "cleaned/labels").iterdir()
    assert [path.name for path in labels] == ["a.txt"]


def test_empty_lines_are_ignored(raw, clean, tmp_path):
    pair(raw, "a", f"\n{VALID}  \n\n")
    assert clean()["operations"] == []
    assert (tmp_path / "cleaned/labels/a.txt").read_text() == VALID


@pytest.mark.parametrize("folder", ["images", "labels"])
def test_folders_inside_the_dataset_stop_the_cleaning(raw, clean, tmp_path, folder):
    pair(raw, "a", VALID)
    (raw / folder / "extra").mkdir()
    with pytest.raises(ValueError, match=f"{folder}/ must not contain folders"):
        clean()
    assert not (tmp_path / "cleaned").exists()


def test_classes_yaml_is_required(raw, clean, tmp_path):
    pair(raw, "a", VALID)
    (raw / "classes.yaml").rename(raw / "data.yaml")
    with pytest.raises(ValueError, match="must contain classes.yaml"):
        clean()
    assert not (tmp_path / "cleaned").exists()


def test_rerun_replaces_the_previous_output(raw, clean, tmp_path):
    pair(raw, "a", VALID)
    pair(raw, "b", VALID)
    clean()
    (raw / "images/b.png").unlink()
    (raw / "labels/b.txt").unlink()
    clean()
    images = (tmp_path / "cleaned/images").iterdir()
    assert [path.name for path in images] == ["a.png"]
    assert not list(tmp_path.glob(".clean-*"))


def test_failed_run_keeps_the_previous_output(raw, clean, tmp_path):
    pair(raw, "a", VALID)
    clean()
    before = snapshot(tmp_path / "cleaned")
    # Every image is excluded, so the new dataset is empty and fails validation.
    (raw / "labels/a.txt").write_text("9 .5 .5 .2 .2", encoding="utf-8")
    with pytest.raises(ValueError, match="failed validation"):
        clean()
    assert snapshot(tmp_path / "cleaned") == before


def test_failed_swap_restores_the_previous_output(raw, clean, tmp_path, monkeypatch):
    pair(raw, "a", VALID)
    clean()
    before = snapshot(tmp_path / "cleaned")
    rename = Path.rename

    def fail_on_new(self, target):
        if self.name == "new":
            raise OSError("disk problem")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", fail_on_new)
    with pytest.raises(OSError, match="disk problem"):
        clean()
    assert snapshot(tmp_path / "cleaned") == before


def test_refuses_to_replace_a_folder_that_is_not_a_dataset(raw, clean, tmp_path):
    pair(raw, "a", VALID)
    (tmp_path / "cleaned").mkdir()
    (tmp_path / "cleaned/notes.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(ValueError, match="Refusing to replace"):
        clean()
    assert (tmp_path / "cleaned/notes.txt").read_text() == "keep me"


@pytest.mark.parametrize("output", ["raw", "raw/cleaned", "."])
def test_output_must_be_outside_the_input(raw, tmp_path, output):
    pair(raw, "a", VALID)
    before = snapshot(raw)
    with pytest.raises(ValueError, match="outside the input"):
        DatasetCleaner(raw, tmp_path / output, tmp_path / "report.json").run()
    assert snapshot(raw) == before


@pytest.mark.parametrize("report", ["raw/images/a.png", "cleaned/report.json"])
def test_report_must_be_outside_the_datasets(raw, tmp_path, report):
    pair(raw, "a", VALID)
    before = snapshot(raw)
    with pytest.raises(ValueError, match="Report must be outside"):
        DatasetCleaner(raw, tmp_path / "cleaned", tmp_path / report).run()
    assert snapshot(raw) == before


def test_command_line(raw, tmp_path, capsys):
    pair(raw, "a", VALID)
    args = [
        "--output",
        str(tmp_path / "out"),
        "--report",
        str(tmp_path / "reports/r.json"),
    ]
    assert main(["--input", str(raw), *args]) == 0
    assert (tmp_path / "reports/r.json").is_file()
    (raw / "classes.yaml").unlink()
    assert main(["--input", str(raw), *args]) == 1
    assert "Cleaning failed" in capsys.readouterr().err
