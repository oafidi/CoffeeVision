import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

from .box import DEFAULT_TOLERANCE, Box, BoxError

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


@dataclass(frozen=True)
class ValidationError:
    """One problem found in the dataset. This is a record, not an exception."""

    file: str
    type: str
    message: str
    image_id: str | None = None
    line: int | None = None

    @property
    def is_blocking(self) -> bool:
        """True for a problem with the dataset itself, not with one sample."""
        return self.image_id is None

    def to_dict(self) -> dict[str, Any]:
        return {key: value for key, value in asdict(self).items() if value is not None}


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


class Validator:
    """Find every problem in a YOLO dataset, without changing it."""

    def __init__(self, root: str | Path, tolerance: float = DEFAULT_TOLERANCE) -> None:
        if not 0 <= tolerance <= 0.001:
            raise ValueError("Tolerance must be between 0 and 0.001")
        self.root = Path(root)
        self.tolerance = tolerance
        self.ids: set[int] | None = None
        self.errors: list[ValidationError] = []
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
        if sample:
            self.invalid.add(path)
        self.errors.append(
            ValidationError(
                file=path.relative_to(self.root).as_posix(),
                type=category,
                message=message,
                image_id=path.stem if sample else None,
                line=line,
            )
        )

    def load_config(self) -> dict[str, Any]:
        """Read the class IDs, and return the rest of the configuration."""
        for name in ("classes.yaml", "data.yaml"):
            path = self.root / name
            if path.is_file():
                try:
                    config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
                    self.ids = class_ids(config)
                    return config if isinstance(config, dict) else {}
                except (OSError, ValueError, yaml.YAMLError) as exc:
                    self.error(path, "invalid_config", str(exc), sample=False)
                    return {}
        self.error(
            self.root,
            "missing_config",
            "Expected classes.yaml or data.yaml",
            sample=False,
        )
        return {}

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

    def check_label(self, path: Path) -> None:
        try:
            lines = path.read_text(encoding="utf-8-sig").splitlines()
        except (UnicodeError, OSError) as exc:
            self.error(path, "unreadable_annotation", f"Cannot read annotation: {exc}")
            return
        seen: dict[Box, int] = {}
        for line, row in enumerate(lines, 1):
            if not row.strip():
                continue
            try:
                box = Box.parse(row)
            except BoxError as exc:
                self.error(path, exc.category, str(exc), line)
                continue
            if box in seen:
                self.error(
                    path,
                    "duplicate_annotation",
                    f"Same annotation as line {seen[box]}",
                    line,
                )
            else:
                seen[box] = line
            if self.ids is not None and box.class_id not in self.ids:
                self.error(
                    path,
                    "invalid_class_id",
                    f"Expected a defined integer class ID, got {box.class_id}",
                    line,
                )
            for category, message in box.problems(self.tolerance):
                self.error(path, category, message, line)

    def check_folder(self, folder: Path) -> None:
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
                self.check_label(path)
            if len(pictures) > 1 or len(annotations) > 1:
                files = pictures + annotations
                names = ", ".join(p.name for p in files)
                self.error(
                    files[0], "ambiguous_match", f"Ambiguous association: {names}"
                )
                self.invalid.update(files)
            if any(path in self.invalid for path in annotations):
                self.invalid.update(pictures)

    def check(self) -> dict[str, Any]:
        """Check the whole dataset and return the report."""
        if not self.root.is_dir():
            self.error(
                self.root,
                "missing_dataset",
                "Dataset directory is missing",
                sample=False,
            )
            return self.report()
        config = self.load_config()
        splits = [s for s in SPLITS if (self.root / s).exists()]
        flat = any((self.root / name).exists() for name in ("images", "labels"))
        if flat or not splits:
            self.check_folder(self.root)
        for split in splits:
            self.check_folder(self.root / split)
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
        return self.report()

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
            "error_counts": dict(Counter(e.type for e in self.errors)),
            "errors": [error.to_dict() for error in self.errors],
        }
