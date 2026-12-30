import csv

import cv2
import numpy as np
import pytest

from src.data import extract_timestamps as module
from src.data.extract_timestamps import (
    ClockFinder,
    ClockStyle,
    TimestampExtractor,
    main,
)

STEP = 34  # pixels between two digits


def style(name, order, gap):
    """A drawn clock: 8 digits for the date, a gap, then 6 digits for the time."""
    scale = 64 / 51
    lefts = tuple(round((i * STEP + gap * (i > 7) + 8) * scale) for i in range(14))
    return ClockStyle(
        name=name,
        example=f"{name}_0",
        width=lefts[-1] + 50,
        date_width=lefts[7] + 42,
        digit_width=42,
        lefts=lefts,
        order=order,
    )


STYLES = (
    style("day_first", "%d%m%Y%H%M%S", 10),
    style("year_first", "%Y%m%d%H%M%S", 30),
)
TIMES = ["10:23:45", "16:07:58", "19:34:20", "08:59:16", "23:48:07", "12:36:49"]


def draw(clock_style, timestamp, digits=14, background=60, size=(1600, 900)):
    """Draw the first digits of a clock at the upper right of a frame."""
    frame = np.full((size[1], size[0], 3), background, dtype=np.uint8)
    gap = 10 if clock_style.name == "day_first" else 30
    for i, digit in enumerate(clock_style.digits(timestamp)[:digits]):
        x = size[0] - 560 + i * STEP + gap * (i > 7)
        cv2.putText(frame, digit, (x, 90), cv2.FONT_HERSHEY_DUPLEX, 1.8, (255,) * 3, 3)
    return frame


@pytest.fixture(scope="module")
def labelled():
    frames, labels = {}, {}
    for clock_style in STYLES:
        for i, time in enumerate(TIMES):
            image_id = f"{clock_style.name}_{i}"
            timestamp = f"2025-03-14 {time}"
            labels[image_id] = {"timestamp": timestamp, "camera": clock_style.name}
            background = 10 + 10 * i
            frames[image_id] = draw(clock_style, timestamp, background=background)
    return frames, labels


@pytest.fixture(scope="module")
def extractor(labelled):
    extractor = TimestampExtractor(STYLES)
    extractor.fit(*labelled)
    return extractor


@pytest.mark.parametrize("size", [(1920, 1080), (1137, 225)])
def test_clock_is_found_in_the_upper_right_quarter(size):
    frame = draw(STYLES[0], "2025-03-14 10:23:45", size=size)
    box = ClockFinder().find(frame)
    assert box is not None
    left, top, right, bottom = box
    rows, columns = np.nonzero(frame.max(axis=2) > 200)
    assert left <= columns.min() and right > columns.max()
    assert top <= rows.min() and bottom > rows.max()


def test_no_clock():
    assert ClockFinder().crop(np.full((900, 1600, 3), 60, dtype=np.uint8)) is None


@pytest.mark.parametrize("clock_style", STYLES, ids=lambda s: s.name)
@pytest.mark.parametrize("background", [20, 40])
def test_reads_new_times_of_each_camera(extractor, clock_style, background):
    for timestamp in ("2025-03-14 21:50:37", "2025-03-14 09:18:42"):
        result = extractor.read(draw(clock_style, timestamp, background=background))
        assert (result.timestamp, result.status) == (timestamp, "read")
        assert result.confidence >= module.MIN_CONFIDENCE


@pytest.mark.parametrize("background", [90, 110])
def test_low_contrast_never_gives_a_wrong_time(extractor, background):
    frame = draw(STYLES[0], "2025-03-14 21:50:37", background=background)
    assert extractor.read(frame).status in ("doubtful", "no_clock")


def test_cut_clock_is_doubtful(extractor):
    result = extractor.read(draw(STYLES[0], "2025-03-14 21:50:37", digits=11))
    assert (result.timestamp, result.status) == ("", "doubtful")


def test_impossible_time_is_doubtful(extractor, monkeypatch):
    monkeypatch.setattr(ClockStyle, "digits", lambda self, _: "14032025216137")
    result = extractor.read(draw(STYLES[0], ""))
    assert (result.timestamp, result.status) == ("", "doubtful")


@pytest.fixture
def dataset(labelled, tmp_path, monkeypatch):
    frames, labels = labelled
    images = tmp_path / "clean/images"
    images.mkdir(parents=True)
    for image_id, frame in frames.items():
        cv2.imwrite(str(images / f"{image_id}.png"), frame)
    new = draw(STYLES[1], "2025-03-14 21:50:37")
    cv2.imwrite(str(images / "new.png"), new)
    cv2.imwrite(str(images / "close_up.JPG"), new[400:, :600])
    with (tmp_path / "labels.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "timestamp", "camera"])
        writer.writerows([i, *label.values()] for i, label in labels.items())
    monkeypatch.setattr(
        module, "TimestampExtractor", lambda: TimestampExtractor(STYLES)
    )
    return tmp_path


def run(folder, output="metadata/timestamps.csv"):
    paths = {"dataset": "clean", "labels": "labels.csv", "output": output}
    return main([x for k, v in paths.items() for x in (f"--{k}", str(folder / v))])


def test_command_writes_one_row_per_image(dataset, labelled):
    assert run(dataset) == 0
    with (dataset / "metadata/timestamps.csv").open(newline="") as stream:
        rows = {row["image_id"]: row for row in csv.DictReader(stream)}
    assert len(rows) == len(labelled[1]) + 2
    for image_id, label in labelled[1].items():
        assert rows[image_id]["timestamp"] == label["timestamp"]
        assert rows[image_id]["status"] == "verified"
    assert rows["new"]["timestamp"] == "2025-03-14 21:50:37"
    assert rows["new"]["status"] == "read"
    assert rows["close_up"]["timestamp"] == ""
    assert rows["close_up"]["status"] == "no_clock"


@pytest.mark.parametrize("output", ["clean/times.csv", "labels.csv", "times.txt"])
def test_unsafe_output_is_refused(dataset, output):
    before = (dataset / "labels.csv").read_bytes()
    with pytest.raises(SystemExit):
        run(dataset, output)
    assert (dataset / "labels.csv").read_bytes() == before


def test_errors_keep_the_previous_file(dataset, capsys):
    run(dataset)
    before = (dataset / "metadata/timestamps.csv").read_bytes()
    (dataset / "clean/images/new.png").write_bytes(b"broken")
    with pytest.raises(SystemExit):
        run(dataset)
    assert "Cannot decode" in capsys.readouterr().err
    (dataset / "clean/images/day_first_1.png").unlink()
    with pytest.raises(SystemExit):
        run(dataset)
    assert "unknown images" in capsys.readouterr().err
    assert (dataset / "metadata/timestamps.csv").read_bytes() == before


def test_unknown_camera_is_refused(dataset, capsys):
    path = dataset / "labels.csv"
    path.write_text(path.read_text().replace("year_first\n", "camera_9\n"))
    with pytest.raises(SystemExit):
        run(dataset)
    assert "Unknown camera" in capsys.readouterr().err
