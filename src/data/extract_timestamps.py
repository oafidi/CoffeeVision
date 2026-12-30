"""Read the date and time printed by the cameras.

The method was chosen in notebooks/02_ocr_analysis.ipynb:
find the clock, align it, cut its 14 digits, and read them with HOG + SVM.
"""

import argparse
import csv
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from sklearn.svm import LinearSVC

from .validate import FORMATS

HEIGHT = 64
MIN_CONFIDENCE = 0.6


@dataclass(frozen=True)
class ClockStyle:
    """How one camera prints its clock, in pixels at the common height."""

    name: str
    example: str
    width: int
    date_width: int
    digit_width: int
    lefts: tuple[int, ...]
    order: str

    def digits(self, timestamp: str) -> str:
        """The 14 digits of a timestamp, as this camera displays them."""
        return datetime.fromisoformat(timestamp).strftime(self.order)


# camera_1: white digits with a thick black outline, day first
# camera_2: thin white digits with a very fine dark border, year first
STYLES = (
    ClockStyle(
        name="camera_1",
        example="image_059",
        width=665,
        date_width=350,
        digit_width=36,
        lefts=(10, 35, 111, 146, 213, 247, 281, 315, 372, 417, 485, 519, 586, 620),
        order="%d%m%Y%H%M%S",
    ),
    ClockStyle(
        name="camera_2",
        example="image_323",
        width=600,
        date_width=330,
        digit_width=32,
        lefts=(10, 45, 80, 115, 171, 206, 262, 297, 349, 384, 435, 470, 521, 556),
        order="%Y%m%d%H%M%S",
    ),
)


@dataclass(frozen=True)
class Reading:
    """The result for one image: verified, read, doubtful or no_clock."""

    status: str
    timestamp: str = ""
    confidence: float | None = None


class ClockFinder:
    """Step 1: find the clock in the upper-right quarter of an image."""

    def find(self, frame: np.ndarray) -> tuple[int, int, int, int] | None:
        """Return the box of the clock (left, top, right, bottom), or None."""
        height, width = frame.shape[:2]
        bottom, left = round(height / 2), round(width / 2)
        quarter = frame[:bottom, left:]
        if min(quarter.shape[:2]) < 2:
            return None
        gray = cv2.cvtColor(quarter, cv2.COLOR_BGR2GRAY).astype(np.int16)
        edges = np.abs(np.diff(gray, axis=1)) > 85

        # The rows of the clock have the most edges.
        counts = edges.sum(axis=1)
        rows = np.flatnonzero(counts >= max(24, counts.max() * 0.40))
        if rows.size < 5:
            return None
        rows = max(self.split(rows, gap=6), key=len)
        y0, y1 = int(rows[0]), int(rows[-1]) + 1
        size = y1 - y0

        counts = edges[y0:y1].sum(axis=0)
        columns = np.flatnonzero(counts >= max(2, size * 0.09))
        if size < 8 or not columns.size:
            return None
        columns = max(self.split(columns, gap=1.45 * size), key=np.ptp)

        margin = round(0.23 * size)
        x0 = max(left, left + int(columns[0]) - margin)
        x1 = min(width, left + int(columns[-1]) + margin + 2)
        if not 8 <= (x1 - x0) / size <= 21:
            return None
        return x0, max(0, y0 - margin), x1, min(bottom, y1 + margin)

    def crop(self, frame: np.ndarray) -> np.ndarray | None:
        """Return the clock in grayscale, or None if there is no complete clock."""
        box = self.find(frame)
        if box is None:
            return None
        x0, y0, x1, y1 = box
        return cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)

    @staticmethod
    def split(positions: np.ndarray, gap: float) -> list[np.ndarray]:
        """Cut a list of positions where two neighbours are too far apart."""
        return np.split(positions, np.flatnonzero(np.diff(positions) > gap) + 1)


class DigitClassifier:
    """Step 3: recognise the digits of all the cameras with HOG and one linear SVM."""

    def __init__(self) -> None:
        self.model = LinearSVC(C=1, random_state=0)

    def fit(self, digits: Sequence[np.ndarray], values: Sequence[str]) -> None:
        self.model.fit([self.hog(digit) for digit in digits], values)

    def predict(self, digits: Sequence[np.ndarray]) -> tuple[str, float]:
        """Return the digits and the confidence of the least certain one."""
        scores = self.model.decision_function([self.hog(digit) for digit in digits])
        values = "".join(self.model.classes_[scores.argmax(axis=1)])
        scores.sort(axis=1)
        return values, float((scores[:, -1] - scores[:, -2]).min())

    @staticmethod
    def hog(digit: np.ndarray) -> np.ndarray:
        """Count the edges in 9 directions, in cells of 8 x 8 pixels."""
        digit = cv2.resize(digit, (32, 64))
        dx = cv2.Sobel(digit, cv2.CV_32F, 1, 0, ksize=1)
        dy = cv2.Sobel(digit, cv2.CV_32F, 0, 1, ksize=1)
        strength, angle = np.hypot(dx, dy), np.degrees(np.arctan2(dy, dx)) % 180
        rows, columns = np.mgrid[:64, :32] // 8
        index = (rows * 4 + columns) * 9 + (angle // 20).astype(int) % 9
        cells = np.bincount(index.ravel(), strength.ravel(), minlength=8 * 4 * 9)
        cells = cells.reshape(8, 4, 9)

        blocks = [
            cells[y : y + 2, x : x + 2].ravel() for y in range(7) for x in range(3)
        ]
        return np.concatenate([b / (np.linalg.norm(b) + 1e-3) for b in blocks])


class CameraReader:
    """Step 2: align the clocks of one camera and cut their digits."""

    def __init__(self, style: ClockStyle) -> None:
        self.style = style
        self.date = np.empty((0, 0), np.float32)

    def fit_date(self, clocks: dict[str, np.ndarray]) -> None:
        """Start from one example, then use the average date, which is cleaner."""
        example = clocks[self.style.example]
        average = self.resize(example, HEIGHT / example.shape[0]).astype(np.float32)
        self.date = average[:, : self.style.date_width]
        for _ in range(2):
            average = np.mean([self.align(c)[1] for c in clocks.values()], axis=0)
            self.date = average[:, : self.style.date_width]

    def align(self, clock: np.ndarray) -> tuple[float, np.ndarray]:
        """Resize and shift a clock to match the reference date, with its score."""
        width = self.style.width
        best_score, best = -1.0, np.zeros((HEIGHT, width), np.float32)
        for scale in np.arange(0.92, 1.081, 0.01) * HEIGHT / clock.shape[0]:
            image = self.resize(clock, scale)
            image = cv2.copyMakeBorder(image, 10, 10, 16, width, cv2.BORDER_REPLICATE)
            image = image.astype(np.float32)
            area = image[:, : self.date.shape[1] + 70]
            scores = cv2.matchTemplate(
                area, self.date[6:-6, 6:-6], cv2.TM_CCOEFF_NORMED
            )
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            if score > best_score:
                left, top = max(x - 6, 0), max(y - 6, 0)
                best_score = score
                best = image[top : top + HEIGHT, left : left + width]
        return best_score, best

    def cut(self, aligned: np.ndarray) -> list[np.ndarray]:
        """Cut the 14 digits at their fixed positions."""
        return [aligned[:, x : x + self.style.digit_width] for x in self.style.lefts]

    @staticmethod
    def resize(image: np.ndarray, scale: float) -> np.ndarray:
        method = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        return cv2.resize(image, None, fx=scale, fy=scale, interpolation=method)


class TimestampExtractor:
    """Run all the steps on a dataset and save the result."""

    def __init__(self, styles: Sequence[ClockStyle] = STYLES) -> None:
        self.finder = ClockFinder()
        self.cameras = {style.name: CameraReader(style) for style in styles}
        self.classifier = DigitClassifier()

    def fit(self, frames: dict[str, np.ndarray], labels: dict[str, dict]) -> None:
        """Learn the date of each camera, then the digits of all the cameras."""
        digits, values = [], []
        for name, camera in self.cameras.items():
            ids = [i for i, label in labels.items() if label["camera"] == name]
            clocks = {i: self.finder.crop(frames[i]) for i in ids}
            clocks = {i: clock for i, clock in clocks.items() if clock is not None}
            camera.fit_date(clocks)
            for image_id, clock in clocks.items():
                digits += camera.cut(camera.align(clock)[1])
                values += camera.style.digits(labels[image_id]["timestamp"])
        self.classifier.fit(digits, values)

    def read(self, frame: np.ndarray) -> Reading:
        """Read an image with the camera whose date looks the most similar."""
        clock = self.finder.crop(frame)
        if clock is None:
            return Reading("no_clock")
        results = [(camera, *camera.align(clock)) for camera in self.cameras.values()]
        camera, _, aligned = max(results, key=lambda result: result[1])
        digits, confidence = self.classifier.predict(camera.cut(aligned))
        return self.check(digits, confidence, camera.style.order)

    @staticmethod
    def check(digits: str, confidence: float, order: str) -> Reading:
        """Refuse an impossible or uncertain time."""
        try:
            time = datetime.strptime(digits, order)
        except ValueError:
            return Reading("doubtful", confidence=confidence)
        if confidence < MIN_CONFIDENCE:
            return Reading("doubtful", confidence=confidence)
        return Reading("read", time.isoformat(sep=" "), confidence)

    def run(self, dataset: Path, labels_path: Path) -> dict[str, Reading]:
        """Learn from the labelled images, then read all the others."""
        labels = self.load_labels(labels_path)
        folder = dataset / "images"
        if not folder.is_dir():
            raise ValueError(f"Missing image directory {folder}")
        files = [p for p in folder.iterdir() if p.suffix.lower() in FORMATS]
        paths = {path.stem: path for path in sorted(files)}
        missing = labels.keys() - paths.keys()
        if missing:
            raise ValueError(f"Labels refer to unknown images: {sorted(missing)}")
        self.fit({i: self.load_image(paths[i]) for i in labels}, labels)
        return {
            image_id: Reading("verified", labels[image_id]["timestamp"])
            if image_id in labels
            else self.read(self.load_image(path))
            for image_id, path in paths.items()
        }

    def load_labels(self, path: Path) -> dict[str, dict]:
        """Read the clocks checked by hand: image_id, timestamp, camera."""
        with path.open(encoding="utf-8", newline="") as stream:
            labels = {row["image_id"]: row for row in csv.DictReader(stream)}
        for image_id, label in labels.items():
            datetime.fromisoformat(label["timestamp"])
            if label.get("camera") not in self.cameras:
                raise ValueError(f"Unknown camera for {image_id}")
        return labels

    @staticmethod
    def load_image(path: Path) -> np.ndarray:
        frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Cannot decode {path}")
        return frame

    @staticmethod
    def save(readings: dict[str, Reading], output: Path) -> None:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["image_id", "timestamp", "confidence", "status"])
            for image_id, r in readings.items():
                confidence = "" if r.confidence is None else f"{r.confidence:.2f}"
                writer.writerow([image_id, r.timestamp, confidence, r.status])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read the camera clock of each image.")
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.suffix != ".csv" or output.is_relative_to(args.dataset.resolve()):
        parser.error("Choose a CSV output outside the dataset")
    if output == args.labels.resolve():
        parser.error("The output must not replace the labels")
    extractor = TimestampExtractor()
    try:
        readings = extractor.run(args.dataset, args.labels)
        extractor.save(readings, output)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    counts = Counter(reading.status for reading in readings.values())
    print(f"{len(readings)} images written to {args.output}: {dict(counts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
