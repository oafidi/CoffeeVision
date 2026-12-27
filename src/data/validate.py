import argparse
import json
import logging
import math
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import yaml
from PIL import Image

FORMATS = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
    ".bmp": "BMP",
    ".webp": "WEBP",
    ".tif": "TIFF",
    ".tiff": "TIFF",
}
SPLITS = ("train", "val", "valid", "validation", "test")
DEFAULT_TOLERANCE = 1e-6


def class_ids(config: Any) -> set[int]:
    names = config.get("names", config) if isinstance(config, dict) else config
    if isinstance(names, list):
        names = dict(enumerate(names))
    if not isinstance(names, dict) or not names:
        raise ValueError("Expected a non-empty class list or ID mapping")
    ids = set()
    for key, name in names.items():
        if (
            not re.fullmatch(r"[0-9]+", str(key))
            or not isinstance(name, str)
            or not name.strip()
        ):
            raise ValueError(f"Invalid class mapping at key {key!r}")
        if int(key) in ids:
            raise ValueError(f"Repeated class ID {key}")
        ids.add(int(key))
    if (
        isinstance(config, dict)
        and "nc" in config
        and (type(config["nc"]) is not int or config["nc"] != len(ids))
    ):
        raise ValueError("nc does not match the number of classes")
    return ids


def check_image(path: Path) -> Iterator[tuple[str, str]]:
    expected = FORMATS.get(path.suffix.lower())
    if not expected:
        yield "unsupported_image_format", f"Unsupported image extension {path.suffix!r}"
    try:
        if path.stat().st_size == 0:
            yield "empty_image", "Image file is empty"
            return
        with Image.open(path) as image:
            if min(image.size) <= 0:
                yield "invalid_image_dimensions", f"Invalid image size {image.size}"
            if expected and image.format != expected:
                yield (
                    "unsupported_image_format",
                    f"Expected {expected}, found {image.format}",
                )
            image.verify()
        with Image.open(path) as image:
            image.load()
    except Exception as exc:  # noqa: BLE001 - Pillow can raise any type on damaged files
        yield "corrupted_image", f"Cannot decode image: {exc}"


def check_box(
    x: float, y: float, w: float, h: float, tolerance: float
) -> Iterator[tuple[str, str]]:
    if not all(0 <= value <= 1 for value in (x, y, w, h)):
        yield (
            "invalid_coordinates",
            f"Expected normalized x, y, width, height, got {(x, y, w, h)}",
        )
    if w <= 0 or h <= 0:
        yield (
            "invalid_box_dimensions",
            f"Width and height must be positive, got {(w, h)}",
        )
        return
    left, right = x - w / 2, x + w / 2
    top, bottom = y - h / 2, y + h / 2
    if not (
        -tolerance <= left < right <= 1 + tolerance
        and -tolerance <= top < bottom <= 1 + tolerance
    ):
        bounds = f"x=[{left:.10g}, {right:.10g}], y=[{top:.10g}, {bottom:.10g}]"
        yield "box_out_of_bounds", f"Invalid box boundaries: {bounds}"


def check_annotation(
    path: Path, ids: set[int] | None, tolerance: float
) -> Iterator[tuple[int | None, str, str]]:
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (UnicodeError, OSError) as exc:
        yield None, "unreadable_annotation", f"Cannot read annotation: {exc}"
        return
    seen: dict[tuple[float, ...], int] = {}
    for line, row in enumerate(lines, 1):
        fields = row.split()
        if not fields:
            continue
        if len(fields) != 5:
            yield line, "invalid_row_format", f"Expected 5 fields, found {len(fields)}"
            continue
        try:
            values = tuple(float(field) for field in fields)
        except ValueError:
            yield line, "non_numeric_value", "All five fields must be numeric"
            continue
        if not all(map(math.isfinite, values)):
            yield line, "non_finite_value", "NaN and infinity are not valid YOLO values"
            continue
        if values in seen:
            yield (
                line,
                "duplicate_annotation",
                f"Same annotation as line {seen[values]}",
            )
        else:
            seen[values] = line
        if not re.fullmatch(r"[0-9]+", fields[0]) or (
            ids is not None and values[0] not in ids
        ):
            yield (
                line,
                "invalid_class_id",
                f"Expected a defined integer class ID, got {fields[0]}",
            )
        _, x, y, w, h = values
        for category, message in check_box(x, y, w, h, tolerance):
            yield line, category, message


class Validator:
    def __init__(self, root: Path, tolerance: float) -> None:
        self.root = root
        self.tolerance = tolerance
        self.errors: list[dict[str, Any]] = []
        self.images: list[Path] = []
        self.labels: list[Path] = []
        self.invalid: set[Path] = set()

    def error(
        self,
        path: Path,
        category: str,
        message: str,
        line: int | None = None,
        *,
        sample: bool = True,
    ) -> None:
        detail: dict[str, Any] = {
            "file": path.relative_to(self.root).as_posix(),
            "type": category,
            "message": message,
        }
        if sample:
            detail["image_id"] = path.stem
            self.invalid.add(path)
        if line is not None:
            detail["line"] = line
        self.errors.append(detail)

    def load_config(self) -> tuple[set[int] | None, dict[str, Any]]:
        for name in ("classes.yaml", "data.yaml"):
            path = self.root / name
            if path.is_file():
                try:
                    config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
                    return class_ids(config), config if isinstance(config, dict) else {}
                except (OSError, ValueError, yaml.YAMLError) as exc:
                    self.error(path, "invalid_config", str(exc), sample=False)
                    return None, {}
        self.error(
            self.root,
            "missing_config",
            "Expected classes.yaml or data.yaml",
            sample=False,
        )
        return None, {}

    def index(self, folder: Path, labels: bool = False) -> defaultdict[str, list[Path]]:
        groups: defaultdict[str, list[Path]] = defaultdict(list)
        if not folder.is_dir():
            self.error(
                folder,
                "missing_directory",
                "Required directory is missing",
                sample=False,
            )
            return groups
        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue
            if labels and path.suffix != ".txt":
                self.error(
                    path, "invalid_annotation_filename", "Expected a .txt label file"
                )
                continue
            key = path.relative_to(folder).with_suffix("").as_posix()
            groups[key].append(path)
        return groups

    def check_folder(self, folder: Path, ids: set[int] | None) -> None:
        images = self.index(folder / "images")
        labels = self.index(folder / "labels", labels=True)
        nested = [
            split
            for split in SPLITS
            if (folder / "images" / split).is_dir()
            or (folder / "labels" / split).is_dir()
        ]
        for split in nested:
            for kind in ("images", "labels"):
                directory = folder / kind / split
                if not directory.is_dir():
                    self.error(
                        directory,
                        "missing_directory",
                        "Required directory is missing",
                        sample=False,
                    )
                elif kind == "images" and not any(
                    key.startswith(f"{split}/") for key in images
                ):
                    self.error(
                        directory, "empty_dataset", "No images found", sample=False
                    )
        if not images and not nested and (folder / "images").is_dir():
            self.error(
                folder / "images", "empty_dataset", "No images found", sample=False
            )
        for key in sorted(images.keys() | labels.keys()):
            pictures, annotations = images[key], labels[key]
            self.images.extend(pictures)
            self.labels.extend(annotations)
            for path in pictures:
                for category, message in check_image(path):
                    self.error(path, category, message)
                if not annotations:
                    self.error(path, "missing_annotation", f"Missing labels/{key}.txt")
            for path in annotations:
                if not pictures:
                    self.error(
                        path, "orphan_annotation", f"No corresponding image for {key}"
                    )
                for line, category, message in check_annotation(
                    path, ids, self.tolerance
                ):
                    self.error(path, category, message, line)
            if len(pictures) > 1 or len(annotations) > 1:
                files = pictures + annotations
                names = ", ".join(p.name for p in files)
                self.error(
                    files[0], "ambiguous_match", f"Ambiguous association: {names}"
                )
                self.invalid.update(files)
            if any(path in self.invalid for path in annotations):
                self.invalid.update(pictures)

    def check(self) -> None:
        if not self.root.is_dir():
            self.error(
                self.root,
                "missing_dataset",
                "Dataset directory is missing",
                sample=False,
            )
            return
        ids, config = self.load_config()
        splits = [s for s in SPLITS if (self.root / s).exists()]
        flat = any((self.root / name).exists() for name in ("images", "labels"))
        if flat or not splits:
            self.check_folder(self.root, ids)
        for split in splits:
            self.check_folder(self.root / split, ids)
        for name in SPLITS:
            if not config.get(name):
                continue
            aliases = (
                ("val", "valid", "validation")
                if name in ("val", "valid", "validation")
                else (name,)
            )
            if not any(
                s in splits or (self.root / "images" / s).is_dir() for s in aliases
            ):
                self.error(
                    self.root / name,
                    "missing_split",
                    f"Missing configured split {name}",
                    sample=False,
                )

    def report(self) -> dict[str, Any]:
        summary = {}
        for kind, paths in (("images", self.images), ("annotation_files", self.labels)):
            failed = sum(path in self.invalid for path in paths)
            summary[f"total_{kind}"] = len(paths)
            summary[f"valid_{kind}"] = len(paths) - failed
            summary[f"invalid_{kind}"] = failed
        summary["total_errors"] = len(self.errors)
        return {
            "dataset": self.root.as_posix(),
            "tolerance": self.tolerance,
            "status": "failed" if self.errors else "passed",
            "summary": summary,
            "error_counts": dict(Counter(e["type"] for e in self.errors)),
            "errors": self.errors,
        }


def validate_dataset(
    dataset: str | Path, tolerance: float = DEFAULT_TOLERANCE
) -> dict[str, Any]:
    if not 0 <= tolerance <= 0.001:
        raise ValueError("Tolerance must be between 0 and 0.001")
    validator = Validator(Path(dataset), tolerance)
    validator.check()
    return validator.report()


def write_report(report: dict[str, Any], output: str | Path) -> None:
    output = Path(output)
    root = Path(report["dataset"]).resolve()
    if output.is_symlink() or output.resolve().is_relative_to(root):
        raise ValueError("Write the report outside the dataset")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        tmp = Path(folder) / "report.json"
        tmp.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        tmp.replace(output)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate images and YOLO detection labels."
    )
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--tolerance",
        type=float,
        default=DEFAULT_TOLERANCE,
        help="Box edge tolerance (0 to 0.001)",
    )
    args = parser.parse_args(argv)
    try:
        report = validate_dataset(args.dataset, args.tolerance)
        write_report(report, args.output)
    except (ValueError, OSError) as exc:
        print(f"Validation could not complete: {exc}", file=sys.stderr)
        return 2
    except Exception:
        logging.getLogger(__name__).exception("Unexpected validation failure")
        return 2
    print(
        f"{report['status']}: {report['summary']['total_errors']} errors. Report: {args.output}"
    )
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
