import csv

import cv2
import numpy as np
import pytest

from src.data import extract_timestamps as ocr


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("29-02-2024 23:59:59", "2024-02-29 23:59:59"),
        ("2025/03/22 22.45.49", "2025-03-22 22:45:49"),
        ("/Q1 -O3-2025 I8:0l:49", "2025-03-01 18:01:49"),
        ("29-02-2025 12:34:56", ""),
        ("31-04-2025 12:34:56", ""),
        ("2025-03-22 24:00:00", ""),
        ("2025-03-22 22:45", ""),
        ("2025-03-22 2?:45:49", ""),
        ("2025-03-22 22:45:49 extra", ""),
    ],
)
def test_normalize(raw, expected):
    assert ocr.normalize(raw) == expected


def test_confidence_and_raw_reading():
    text = "01-03-2025 18:09:49"
    assert ocr.classify(text, 0.7, 0.7).status == "valid"
    assert ocr.classify(text, 0.69, 0.7) == ocr.Prediction(text, "", 0.69, "unreadable")
    assert ocr.classify(text, float("nan"), 0.7) == ocr.Prediction(text)
    assert ocr.classify("31-02-2025 12:34:56", 0.9, 0.7).status == "invalid"


@pytest.mark.parametrize("width, height", [(320, 180), (1920, 1080)])
def test_relative_region(width, height):
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    crop, found = ocr.locate(frame, (0.0, 0.5, 0.75, 1.0), fixed=True)
    assert found and crop.shape == (height // 2, width * 3 // 4, 3)
    assert ocr.predict(frame, None, ocr.Settings()).status == "missing"
    frame[-1, -1] = 255
    assert ocr.predict(frame, None, ocr.Settings()).status == "unreadable"


@pytest.mark.parametrize("params", [{"roi": (0, 1, 1, 0)}, {"block": 4}, {"confidence": 1.1}])
def test_invalid_settings(params):
    with pytest.raises(ValueError):
        ocr.Settings(**params)


def test_retry_only_after_rejection(monkeypatch):
    text = "22-03-2025 22:45:49"
    readings = iter([("partial", 0.8), (text, 0.94), (text, 0.88)])
    monkeypatch.setattr(ocr, "read_text", lambda engine, image: next(readings))
    crop = np.zeros((32, 320, 3), dtype=np.uint8)
    for score in (0.94, 0.88):
        assert ocr.recognize(crop, None, ocr.Settings()) == ocr.Prediction(
            text, "2025-03-22 22:45:49", score, "valid"
        )


def test_cli_preserves_inputs_and_continues_after_corruption(tmp_path, monkeypatch):
    dataset = tmp_path / "raw"
    images = dataset / "images"
    images.mkdir(parents=True)
    (images / "frame.jpg").write_bytes(b"corrupt")
    (dataset / "annotation.txt").write_text("unchanged")
    assert cv2.imwrite(str(images / "frame.png"), np.zeros((100, 500, 3), dtype=np.uint8))
    before = {p: p.read_bytes() for p in dataset.rglob("*") if p.is_file()}
    output = tmp_path / "metadata/timestamps.csv"
    monkeypatch.setattr(ocr, "build_engine", lambda height: None)
    monkeypatch.setattr(ocr, "read_text", lambda engine, image: ("2025-03-22 22:45:49", 0.9))
    assert ocr.main(["--dataset", str(dataset), "--output", str(output), "--fixed-roi"]) == 0
    with output.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert rows[0]["status"] == "unreadable" and rows[0]["timestamp"] == ""
    assert rows[1]["status"] == "valid" and rows[1]["confidence"] == "0.9"
    assert rows[0]["image_id"] != rows[1]["image_id"]
    with pytest.raises(ValueError):
        ocr.extract_dataset(dataset, dataset / "results.csv")
    assert before == {p: p.read_bytes() for p in dataset.rglob("*") if p.is_file()}
