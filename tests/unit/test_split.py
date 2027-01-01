import csv
from collections import Counter
from datetime import datetime, timedelta

import pytest

from src.data.split import DatasetSplitter, GroupBuilder, read_rows


def test_temporally_close_images_stay_together():
    start = datetime(2025, 3, 1)
    times = {
        "a": start,
        "b": start + timedelta(seconds=29),
        "c": start + timedelta(seconds=59),
    }
    groups = GroupBuilder().build(set(times), times, [("a", "c", 0.99)])
    assert groups["a"] == groups["b"]
    assert groups["b"] != groups["c"]


def test_untimed_image_joins_its_best_match():
    start = datetime(2025, 3, 1)
    times = {"a": start, "b": start + timedelta(minutes=2)}
    groups = GroupBuilder().build(
        {"a", "b", "c", "d"}, times, [("c", "a", 0.8), ("b", "c", 0.9)]
    )
    assert groups["c"] == groups["b"]
    assert groups["c"] != groups["a"]
    assert groups["d"] not in (groups["a"], groups["b"])


def test_split_keeps_groups_and_is_repeatable():
    groups = {f"i{i}": i // 2 for i in range(20)}
    objects = {key: Counter({i % 3: 1}) for i, key in enumerate(groups)}
    cameras = {key: f"camera_{i % 2}" for i, key in enumerate(groups)}
    splitter = DatasetSplitter(seed=42, trials=200)
    first = splitter.assign(groups, objects, cameras)
    assert first == splitter.assign(groups, objects, cameras)
    assert set(first.values()) == {"train", "val", "test"}
    assert first[0] == "train"
    assert all(
        first[groups[a]] == first[groups[b]]
        for a in groups
        for b in groups
        if groups[a] == groups[b]
    )


def test_missing_file_is_clear(tmp_path):
    with pytest.raises(ValueError, match="Missing file"):
        read_rows(tmp_path / "missing.csv", {"image_id"})
    with pytest.raises(ValueError, match="Missing images or labels"):
        DatasetSplitter.load_objects(tmp_path / "missing")


def test_invalid_pair_is_rejected():
    with pytest.raises(ValueError, match="Unknown image"):
        GroupBuilder().build({"a"}, {}, [("a", "missing", 0.9)])


def test_output_contains_each_image_once(tmp_path):
    dataset = tmp_path / "dataset"
    (dataset / "images").mkdir(parents=True)
    (dataset / "labels").mkdir()
    for key in ("a", "b", "c"):
        (dataset / "images" / f"{key}.jpg").touch()
        (dataset / "labels" / f"{key}.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    times = tmp_path / "times.csv"
    times.write_text(
        "image_id,timestamp\na,2025-03-01 00:00:00\n"
        "b,2025-03-01 00:01:00\nc,2025-03-01 00:02:00\n"
    )
    pairs = tmp_path / "pairs.csv"
    pairs.write_text("image_a,image_b,score\n")
    output = tmp_path / "splits.csv"
    DatasetSplitter(trials=200).run(dataset, times, pairs, output)
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert sorted(row["image_id"] for row in rows) == ["a", "b", "c"]
    assert {row["split"] for row in rows} == {"train", "val", "test"}
