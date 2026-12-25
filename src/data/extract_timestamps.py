import argparse
import csv
import logging
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import cv2
import numpy as np
from rapidocr_onnxruntime.ch_ppocr_v3_rec.text_recognize import TextRecognizer

from .validate import FORMATS

ROI = (0.5, 0.0, 1.0, 0.13)
STRATEGIES = (
    "original",
    "gray",
    "bicubic",
    "clahe",
    "otsu",
    "adaptive",
    "denoise",
    "gray+bicubic",
    "bicubic+clahe",
    "clahe+otsu",
    "denoise+adaptive",
    "bicubic+denoise+clahe",
    "denoise+otsu",
    "adaptive+bicubic",
)


@dataclass(frozen=True)
class Settings:
    roi: tuple[float, float, float, float] = ROI
    fixed: bool = False
    strategy: str = "original"
    fallback: str | None = "clahe"
    confidence: float = 0.70
    height: int = 48
    scale: float = 2.0
    clip: float = 2.0
    block: int = 31
    offset: float = 7

    def __post_init__(self):
        x0, y0, x1, y1 = self.roi
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("ROI must satisfy 0 <= left < right <= 1 and 0 <= top < bottom <= 1")
        if not 0 <= self.confidence <= 1 or self.height not in (32, 48):
            raise ValueError("Invalid recognition confidence or input height")
        if not (0 < self.scale <= 8 and 0 < self.clip < math.inf and math.isfinite(self.offset)):
            raise ValueError("Invalid scale, contrast limit or threshold offset")
        if self.block < 3 or self.block % 2 == 0:
            raise ValueError("Adaptive threshold block must be odd and at least 3")
        if self.strategy not in STRATEGIES or (self.fallback and self.fallback not in STRATEGIES):
            raise ValueError("Unknown preprocessing strategy")


class Prediction(NamedTuple):
    raw_ocr_text: str = ""
    timestamp: str = ""
    confidence: float | None = None
    status: str = "unreadable"


def build_engine(height: int = 48) -> TextRecognizer:
    model = files("rapidocr_onnxruntime") / "models/ch_PP-OCRv3_rec_infer.onnx"
    return TextRecognizer(
        {
            "use_cuda": False,
            "model_path": str(model),
            "rec_img_shape": [3, height, 320],
            "rec_batch_num": 1,
        }
    )


def find_region(
    frame: np.ndarray, roi=ROI, fixed: bool = False
) -> tuple[tuple[int, int, int, int], bool]:
    height, width = frame.shape[:2]
    left, top, right, bottom = (
        round(p * size) for p, size in zip(roi, (width, height, width, height))
    )
    window = left, top, right, bottom
    patch = frame[top:bottom, left:right]
    if min(patch.shape[:2]) < 2:
        return window, False
    if fixed:
        return window, True
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    edges = np.abs(np.diff(gray.astype(np.int16), axis=1)) > 85
    rows = edges.sum(axis=1)
    active = np.flatnonzero(rows >= max(24, rows.max() * 0.40))
    if active.size < 5:
        return window, False
    runs = np.split(active, np.flatnonzero(np.diff(active) > 6) + 1)
    band = max(runs, key=len)
    y0, y1 = int(band[0]), int(band[-1]) + 1
    h = y1 - y0
    columns = np.flatnonzero(edges[y0:y1].sum(axis=0) >= max(2, h * 0.09))
    if h < 8 or not columns.size:
        return window, False
    groups = np.split(columns, np.flatnonzero(np.diff(columns) > 1.45 * h) + 1)
    text = max(groups, key=lambda g: g[-1] - g[0])
    margin = round(0.23 * h)
    x0 = max(left, left + int(text[0]) - margin)
    x1 = min(right, left + int(text[-1]) + margin + 2)
    bounds = x0, max(top, top + y0 - margin), x1, min(bottom, top + y1 + margin)
    return bounds, 8 <= (x1 - x0) / h <= 21


def locate(frame: np.ndarray, roi=ROI, fixed: bool = False) -> tuple[np.ndarray, bool]:
    (left, top, right, bottom), found = find_region(frame, roi, fixed)
    return frame[top:bottom, left:right], found


def read_text(engine: TextRecognizer, crop: np.ndarray) -> tuple[str, float]:
    if crop.ndim == 2:
        crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    text, score = engine(crop)[0][0]
    return text, float(score)


def preprocess(crop: np.ndarray, strategy: str, settings: Settings) -> np.ndarray:
    image = crop
    for step in strategy.split("+"):
        if step == "original":
            continue
        if step == "bicubic":
            image = cv2.resize(
                image, None, fx=settings.scale, fy=settings.scale, interpolation=cv2.INTER_CUBIC
            )
            continue
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if step == "clahe":
            image = cv2.createCLAHE(clipLimit=settings.clip, tileGridSize=(8, 8)).apply(image)
        elif step == "otsu":
            image = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        elif step == "adaptive":
            image = cv2.adaptiveThreshold(
                image,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                settings.block,
                settings.offset,
            )
        elif step == "denoise":
            image = cv2.medianBlur(image, 3)
        elif step != "gray":
            raise ValueError(f"Unknown preprocessing step {step}")
    return image


def normalize(text: str) -> str:
    compact = re.sub(r"\s+", "", text).translate(
        str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "|": "1"})
    )
    compact = compact.strip("/.,")
    compact = re.sub(r"^Q(?=[0-9][-./])", "0", compact)
    match = re.fullmatch(
        r"([0-9]{4}[-./][0-9]{2}[-./][0-9]{2}|[0-9]{2}[-./][0-9]{2}[-./][0-9]{4})([0-9]{2})[:./]([0-9]{2})[:./]([0-9]{2})",
        compact,
    )
    if not match:
        return ""
    date, hour, minute, second = match.groups()
    first, month, last = re.split(r"[-./]", date)
    year, day = (first, last) if len(first) == 4 else (last, first)
    try:
        return datetime(*map(int, (year, month, day, hour, minute, second))).isoformat(sep=" ")
    except ValueError:
        return ""


def classify(text: str, score: float, threshold: float) -> Prediction:
    if not text.strip() or not math.isfinite(score) or score < threshold:
        return Prediction(text, "", score if math.isfinite(score) else None)
    stamp = normalize(text)
    return Prediction(text, stamp, score, "valid" if stamp else "invalid")


def recognize(crop: np.ndarray, engine: TextRecognizer, settings: Settings) -> Prediction:
    def attempt(strategy):
        image = preprocess(crop, strategy, settings)
        text, score = read_text(engine, image)
        return classify(text, score, settings.confidence)

    first = attempt(settings.strategy)
    if first.timestamp or not settings.fallback or settings.fallback == settings.strategy:
        return first
    retry = attempt(settings.fallback)
    return retry if retry.timestamp or not first.raw_ocr_text.strip() else first


def predict(frame: np.ndarray, engine: TextRecognizer, settings: Settings) -> Prediction:
    crop, found = locate(frame, settings.roi, settings.fixed)
    if not found:
        if np.ptp(frame) == 0:
            return Prediction(status="missing")
        return Prediction()
    return recognize(crop, engine, settings)


def image_paths(dataset: Path) -> list[Path]:
    folder = dataset / "images" if (dataset / "images").is_dir() else dataset
    if not folder.is_dir():
        raise ValueError(f"Missing image directory {folder}")
    paths = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in FORMATS)
    if not paths:
        raise ValueError(f"No images found in {folder}")
    return paths


def extract_dataset(dataset: Path, output: Path, settings: Settings = Settings()) -> Counter:
    dataset, output = Path(dataset), Path(output)
    if (
        output.suffix.lower() != ".csv"
        or output.is_symlink()
        or output.resolve().is_relative_to(dataset.resolve())
    ):
        raise ValueError("Choose a CSV output outside the input dataset")
    paths = image_paths(dataset)
    ids = Counter(p.stem for p in paths)
    engine = build_engine(settings.height)
    counts = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        tmp = Path(folder) / "timestamps.csv"
        with tmp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["image_id", *Prediction._fields])
            for path in paths:
                image_id = (
                    path.stem if ids[path.stem] == 1 else path.relative_to(dataset).as_posix()
                )
                try:
                    frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if frame is None:
                        raise ValueError("Image decoding failed")
                    result = predict(frame, engine, settings)
                except Exception:
                    logging.getLogger(__name__).exception("Cannot process %s", path)
                    result = Prediction()
                writer.writerow([image_id, *result])
                counts[result.status] += 1
        tmp.replace(output)
    return counts


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read camera timestamps into one CSV row per image."
    )
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--roi",
        nargs=4,
        type=float,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        default=ROI,
        help="Normalized search window",
    )
    parser.add_argument(
        "--fixed-roi", action="store_true", help="Use the supplied crop without text localization"
    )
    parser.add_argument("--strategy", choices=STRATEGIES, default="original")
    parser.add_argument("--fallback", choices=(*STRATEGIES, "none"), default="clahe")
    parser.add_argument("--min-confidence", type=float, default=0.70)
    parser.add_argument("--height", type=int, choices=(32, 48), default=48)
    parser.add_argument("--scale", type=float, default=2.0)
    parser.add_argument("--clip", type=float, default=2.0)
    parser.add_argument("--block", type=int, default=31)
    parser.add_argument("--offset", type=float, default=7)
    args = parser.parse_args(argv)
    try:
        settings = Settings(
            roi=tuple(args.roi),
            fixed=args.fixed_roi,
            strategy=args.strategy,
            fallback=None if args.fallback == "none" else args.fallback,
            confidence=args.min_confidence,
            height=args.height,
            scale=args.scale,
            clip=args.clip,
            block=args.block,
            offset=args.offset,
        )
        counts = extract_dataset(args.dataset, args.output, settings)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{sum(counts.values())} records written to {args.output} {dict(counts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
