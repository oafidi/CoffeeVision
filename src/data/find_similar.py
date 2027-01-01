"""Find similar image pairs using the colour histogram."""

import argparse
import csv
import os
import sys
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from .validate import FORMATS

DEFAULT_THRESHOLD = 0.897


class ColourHistogram:
    """Compare the amount of each colour in two images, without their position."""

    def describe(self, image: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(cv2.resize(image, (256, 256)), cv2.COLOR_BGR2HSV)
        counts = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        counts = counts.astype(np.float64).ravel()
        return np.sqrt(counts / counts.sum())

    def compare(self, a: np.ndarray, b: np.ndarray) -> float:
        """Return 1 minus the Bhattacharyya distance: 1 means the same colours."""
        return 1.0 - float(np.sqrt(np.clip(1.0 - np.dot(a, b), 0.0, 1.0)))


class SimilarPairFinder:
    """Describe each image once and export qualifying unordered pairs."""

    def __init__(self, method: ColourHistogram, threshold: float = DEFAULT_THRESHOLD):
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1")
        self.method = method
        self.threshold = threshold

    def run(self, dataset: Path, output: Path) -> int:
        images_dir = dataset / "images"
        if not images_dir.is_dir():
            raise ValueError(f"Missing image directory: {images_dir}")
        if output.suffix.lower() != ".csv" or output.is_symlink():
            raise ValueError("Output must be a CSV file")
        if output.resolve().is_relative_to(dataset.resolve()):
            raise ValueError("Write the CSV outside the dataset")
        paths = sorted(p for p in images_dir.iterdir() if p.is_file())
        if not paths:
            raise ValueError(f"No images found in {images_dir}")
        if len({p.stem for p in paths}) != len(paths):
            raise ValueError("Image IDs must be unique")
        descriptors = []
        for path in paths:
            if path.suffix.lower() not in FORMATS:
                raise ValueError(f"Unsupported image: {path}")
            try:
                image = cv2.imdecode(
                    np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR
                )
            except (OSError, ValueError, cv2.error) as exc:
                raise ValueError(f"Cannot read image: {path}") from exc
            if image is None:
                raise ValueError(f"Cannot read image: {path}")
            descriptors.append((path.stem, self.method.describe(image)))

        output.parent.mkdir(parents=True, exist_ok=True)
        temp_path = None
        count = 0
        try:
            with NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                dir=output.parent,
                suffix=".tmp",
                delete=False,
            ) as stream:
                temp_path = Path(stream.name)
                writer = csv.writer(stream)
                writer.writerow(["image_a", "image_b", "score"])
                for (a, desc_a), (b, desc_b) in combinations(descriptors, 2):
                    score = self.method.compare(desc_a, desc_b)
                    if score >= self.threshold:
                        writer.writerow([a, b, format(score, ".17g")])
                        count += 1
            os.replace(temp_path, output)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
        return count


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Find similar image pairs using colour histograms."
    )
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args(argv)
    try:
        count = SimilarPairFinder(ColourHistogram(), args.threshold).run(
            args.dataset, args.output
        )
    except (OSError, ValueError, cv2.error) as exc:
        print(f"Similarity search failed: {exc}", file=sys.stderr)
        return 1
    print(f"{count} similar pairs written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
