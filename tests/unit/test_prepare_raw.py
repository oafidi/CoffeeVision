import io
import json
from zipfile import ZipFile

import pytest
import yaml

from src.data import prepare_raw


def test_prepare_merges_and_renames(tmp_path):
    source, raw = tmp_path / "export.zip", tmp_path / "raw"
    splits = ("train", "valid", "test")
    with ZipFile(source, "w") as archive:
        for split in splits:
            archive.writestr(f"{split}/_darknet.labels", "tea\ncoffee\n")
            archive.writestr(f"{split}/frame.jpg", f"{split} image")
            archive.writestr(f"{split}/frame.txt", f"1 0.5 0.5 0.1 0.2 {split}")

    assert prepare_raw.prepare(source, raw) == 3
    assert yaml.safe_load((raw / "classes.yaml").read_text()) == {
        "names": {0: "tea", 1: "coffee"}
    }
    for i, split in enumerate(splits, start=1):
        assert (raw / f"images/image_{i:03d}.jpg").read_text() == f"{split} image"
        assert (raw / f"labels/image_{i:03d}.txt").read_text().endswith(split)


def test_prepare_stops_when_a_label_is_missing(tmp_path):
    source = tmp_path / "export.zip"
    with ZipFile(source, "w") as archive:
        archive.writestr("train/_darknet.labels", "tea\ncoffee\n")
        archive.writestr("train/frame.jpg", "image without a label file")

    with pytest.raises(KeyError, match="train/frame.txt"):
        prepare_raw.prepare(source, tmp_path / "raw")


def test_download_waits_for_export(tmp_path, monkeypatch):
    replies = [
        {"progress": 0.5},
        {"export": {"link": "https://example.test/export.zip"}},
    ]
    monkeypatch.setenv("ROBOFLOW_API_KEY", "test-key")
    monkeypatch.setattr(
        prepare_raw,
        "urlopen",
        lambda url, timeout: io.BytesIO(json.dumps(replies.pop(0)).encode()),
    )
    monkeypatch.setattr(
        prepare_raw, "urlretrieve", lambda url, path: path.write_text(url)
    )
    monkeypatch.setattr(prepare_raw.time, "sleep", lambda seconds: None)
    target = prepare_raw.download(tmp_path / "source/export.zip")
    assert target.read_text() == "https://example.test/export.zip"


def test_api_key_from_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("ROBOFLOW_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(KeyError, match="ROBOFLOW_API_KEY"):
        prepare_raw.read_api_key()
    (tmp_path / ".env").write_text('ROBOFLOW_API_KEY="abc"\n')
    assert prepare_raw.read_api_key() == "abc"
