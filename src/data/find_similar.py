"""Find similar image pairs using ImageNet features benchmarked in notebook 03."""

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

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "squeezenet1.1-7.onnx"
DEFAULT_THRESHOLD = 0.9363216757774353


class SqueezeNetEmbedding:
    """Extract pooled ImageNet features from SqueezeNet's final fire module."""

    def __init__(self, model_path: Path = MODEL_PATH):
        if not model_path.is_file():
            raise ValueError(f"Missing SqueezeNet model: {model_path}")
        self.net = cv2.dnn.readNetFromONNX(str(model_path))

    def describe(self, image: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(cv2.resize(image, (224, 224)), cv2.COLOR_BGR2RGB)
        rgb = rgb.astype(np.float32) / 255
        rgb = (rgb - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
            [0.229, 0.224, 0.225], np.float32
        )
        self.net.setInput(np.transpose(rgb, (2, 0, 1))[None])
        features = self.net.forward("squeezenet0_concat7")[0]
        vector = features.mean(axis=(1, 2))
        return vector / max(float(np.linalg.norm(vector)), 1e-12)

    def compare(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.clip(np.dot(a, b), 0.0, 1.0))


class SimilarPairFinder:
    """Describe each image once and export qualifying unordered pairs."""

    def __init__(
        self, method: SqueezeNetEmbedding, threshold: float = DEFAULT_THRESHOLD
    ):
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
        description="Find similar image pairs using SqueezeNet embeddings."
    )
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args(argv)
    try:
        count = SimilarPairFinder(SqueezeNetEmbedding(), args.threshold).run(
            args.dataset, args.output
        )
    except (OSError, ValueError, cv2.error) as exc:
        print(f"Similarity search failed: {exc}", file=sys.stderr)
        return 1
    print(f"{count} similar pairs written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
