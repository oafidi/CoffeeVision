import csv
import shutil
from zipfile import ZipFile

import pytest
import yaml
from PIL import Image

from src.data.exploration import (
    compare_images,
    fingerprints,
    measure,
    overlap_candidates,
)
from src.data.prepare_raw import prepare


@pytest.fixture
def export(tmp_path):
    root = tmp_path / "export"
    root.mkdir()
    (root / "data.yaml").write_text("names: [tea, coffee]\nnc: 2\n")
    for i, split in enumerate(["train", "valid", "test"]):
        folder = root / split
        (folder / "images").mkdir(parents=True)
        (folder / "labels").mkdir()
        Image.new("RGB", (17 + i, 21), "red").save(folder / "images/frame.png")
        (folder / "labels/frame.txt").write_bytes(b"1 0.500 0.5 0.1 0.2\r\n" if i else b"")
    return root


@pytest.mark.parametrize("zipped", [False, True])
def test_merge_preserves_pairs_and_ids(export, tmp_path, zipped):
    source = (
        shutil.make_archive(str(tmp_path / "archive"), "zip", tmp_path, "export")
        if zipped
        else export
    )
    dest = tmp_path / "raw"
    assert prepare(source, dest, 3) == 3
    assert yaml.safe_load((dest / "classes.yaml").read_text()) == {"names": {0: "tea", 1: "coffee"}}
    with (dest / "filename_mapping.csv").open(newline="") as f:
        mapping = list(csv.DictReader(f))
    assert len(mapping) == 3
    for i, split in enumerate(["train", "valid", "test"], start=1):
        stem = f"image_{i:03d}"
        assert mapping[i - 1] == {
            "original_path": f"{split}/images/frame.png",
            "new_filename": f"{stem}.png",
        }
        for folder, ext in [("images", ".png"), ("labels", ".txt")]:
            original = export / split / folder / ("frame" + ext)
            assert (dest / folder / (stem + ext)).read_bytes() == original.read_bytes()
    with pytest.raises(FileExistsError):
        prepare(source, dest, 3)


@pytest.mark.parametrize("error", ["missing", "orphan", "ambiguous", "augmented", "count"])
def test_rejects_incomplete_or_processed_exports(export, tmp_path, error):
    if error == "missing":
        (export / "train/labels/frame.txt").unlink()
    if error == "orphan":
        (export / "test/labels/extra.txt").touch()
    if error == "ambiguous":
        Image.new("RGB", (32, 32)).save(export / "valid/images/frame.jpg")
    if error == "augmented":
        (export / "README.roboflow.txt").write_text("Resize to 640x640 (Stretch)")
    dest = tmp_path / "raw"
    with pytest.raises(ValueError):
        prepare(export, dest, 721 if error == "count" else 3)
    assert not dest.exists()


def test_nonsequential_ids(export, tmp_path):
    (export / "data.yaml").write_text("names: {1: coffee, 7: water}\n")
    prepare(export, tmp_path / "raw", 3)
    classes = yaml.safe_load((tmp_path / "raw/classes.yaml").read_text())
    assert classes["names"] == {1: "coffee", 7: "water"}


@pytest.mark.parametrize("conflicting", [False, True])
def test_repeated_roboflow_config(export, tmp_path, conflicting):
    path = tmp_path / "source.zip"
    config = (export / "data.yaml").read_bytes()
    with ZipFile(path, "w") as archive:
        for f in export.rglob("*"):
            if f.is_file():
                archive.write(f, f.relative_to(export))
        with pytest.warns(UserWarning, match="Duplicate name"):
            archive.writestr("data.yaml", b"names: [coffee, tea]" if conflicting else config)
    if conflicting:
        with pytest.raises(ValueError, match="Conflicting"):
            prepare(path, tmp_path / "raw", 3)
    else:
        assert prepare(path, tmp_path / "raw", 3) == 3


def test_zip_traversal(tmp_path):
    with ZipFile(tmp_path / "bad.zip", "w") as f:
        f.writestr("../bad.txt", "unexpected path")
    with pytest.raises(ValueError, match="Unsafe"):
        prepare(tmp_path / "bad.zip", tmp_path / "raw")
    assert not (tmp_path / "raw").exists()


def test_darknet_export(tmp_path):
    source = tmp_path / "original.zip"
    with ZipFile(source, "w") as z:
        for split in ("train", "valid", "test"):
            z.writestr(f"{split}/_darknet.labels", "tea\ncoffee\n")
            z.writestr(f"{split}/cup.jpg", b"original bytes")
            z.writestr(f"{split}/cup.txt", "1 0.25 0.50 0.25 0.50")
    raw = tmp_path / "raw"
    assert prepare(source, raw, 3) == 3
    assert yaml.safe_load((raw / "classes.yaml").read_bytes())["names"] == {0: "tea", 1: "coffee"}
    assert (raw / "labels/image_002.txt").read_bytes() == b"1 0.25 0.50 0.25 0.50"
    assert "valid/cup.jpg,image_002.jpg" in (raw / "filename_mapping.csv").read_text()


def test_conflicting_darknet_names(tmp_path):
    with ZipFile(tmp_path / "bad.zip", "w") as z:
        z.writestr("train/_darknet.labels", "tea\ncoffee")
        z.writestr("valid/_darknet.labels", "coffee\ntea")
    with pytest.raises(ValueError, match="inconsistent Darknet"):
        prepare(tmp_path / "bad.zip", tmp_path / "raw", 3)


def test_segment_rows_are_not_silently_rewritten(export, tmp_path):
    label = export / "train/labels/frame.txt"
    original = b"0 0.1 0.1 0.2 0.4 0.5 0.5"
    label.write_bytes(original)
    with pytest.raises(ValueError, match="five fields"):
        prepare(export, tmp_path / "raw", 3)
    assert label.read_bytes() == original


@pytest.mark.parametrize("version", [1, 2])
def test_universe_versions_are_not_originals(export, tmp_path, version):
    with (export / "data.yaml").open("a") as f:
        f.write(f"roboflow:\n  project: coffee-cups-counting-jwdpf\n  version: {version}\n")
    with pytest.raises(ValueError, match="resize and augment"):
        prepare(export, tmp_path / "raw", 3)


def test_read_only_measurements(export, tmp_path):
    shutil.copyfile(export / "train/images/frame.png", export / "test/images/frame.png")
    with (export / "valid/labels/frame.txt").open("a") as f:
        f.write("0 0.51 0.52 0.1 0.2\n")
    raw = tmp_path / "raw"
    prepare(export, raw, 3)
    before = fingerprints(raw)
    images, boxes, classes = measure(raw, before)
    assert classes == ["tea", "coffee"]
    assert images.objects.tolist() == [0, 2, 1]
    assert boxes.label.tolist() == ["coffee", "tea", "coffee"]
    assert boxes.area.tolist() == pytest.approx([0.02] * 3)
    assert boxes.aspect.iloc[0] == pytest.approx((18 * 0.1) / (21 * 0.2))
    assert overlap_candidates(boxes) == ["image_002"]
    distances, pairs = compare_images(images)
    assert len(pairs) == 3
    assert distances[0, 2] == 0
    assert pairs.exact.sum() == 1
    assert fingerprints(raw) == before
