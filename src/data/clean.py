"""Clean a flat YOLO dataset: fix what is safe, exclude the rest, report both."""

import argparse
import json
import shutil
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .box import Box, BoxError
from .validate import ValidationError, Validator

DATASET_CONTENT = {"classes.yaml", "images", "labels"}


class DatasetCleaner:
    """Build a clean copy of a dataset."""

    def __init__(
        self,
        source: Path,
        output: Path,
        report_path: Path,
    ) -> None:
        self.source = Path(source).resolve()
        self.output = Path(output).resolve()
        self.report_path = Path(report_path).resolve()
        self.ids: set[int] = set()
        self.image_errors: dict[str, str] = {}
        self.operations: list[dict[str, Any]] = []

    def run(self) -> dict[str, Any]:
        """Clean the dataset, save it with its report, and return the report."""
        self.check_paths()
        errors = self.validate_source()
        self.operations = []
        images = self.index_images()

        self.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.output.parent, prefix=".clean-") as folder:
            staged = Path(folder) / "new"
            (staged / "images").mkdir(parents=True)
            (staged / "labels").mkdir()
            shutil.copy2(self.source / "classes.yaml", staged)
            for image_id, paths in sorted(images.items()):
                self.clean_image(image_id, paths, staged)
            self.record_unused_labels(images)
            self.check_result(staged)
            report = self.build_report(images, errors, staged)
            self.replace_output(staged, Path(folder) / "old")
        self.save_report(report)
        return report

    def check_paths(self) -> None:
        """Refuse paths that could damage the source or unrelated files."""
        if self.output.is_relative_to(self.source) or self.source.is_relative_to(
            self.output
        ):
            raise ValueError("Output must be outside the input")
        if self.output.exists() and (
            not self.output.is_dir()
            or {path.name for path in self.output.iterdir()} != DATASET_CONTENT
        ):
            raise ValueError(
                f"Refusing to replace {self.output}: it must contain only "
                f"{', '.join(sorted(DATASET_CONTENT))}"
            )
        if any(
            self.report_path.is_relative_to(folder)
            for folder in (self.source, self.output)
        ):
            raise ValueError("Report must be outside the datasets")

    def validate_source(self) -> list[ValidationError]:
        """Find the problems, and stop if the dataset itself is unusable."""
        validator = Validator(self.source)
        validator.check()
        blocking = [error.message for error in validator.errors if error.is_blocking]
        if blocking:
            raise ValueError(f"Fix the dataset first: {'; '.join(blocking)}")
        if validator.ids is None or not (self.source / "classes.yaml").is_file():
            raise ValueError("Input must contain classes.yaml")
        for name in ("images", "labels"):
            if any(path.is_dir() for path in (self.source / name).iterdir()):
                raise ValueError(f"{name}/ must not contain folders")
        self.ids = validator.ids
        self.image_errors = {}
        for error in validator.errors:
            if error.file.startswith("images/") and error.type not in (
                "missing_annotation",
                "ambiguous_match",
            ):
                self.image_errors.setdefault(error.file, error.type)
        return validator.errors

    def parse_row(self, row: str) -> Box | None:
        """Read a row, or return None if it is malformed or its class is unknown."""
        try:
            box = Box.parse(row)
        except BoxError:
            return None
        return box if box.class_id in self.ids else None

    def index_images(self) -> dict[str, list[Path]]:
        images = defaultdict(list)
        for path in sorted((self.source / "images").iterdir()):
            images[path.stem].append(path)
        return dict(images)

    def clean_image(self, image_id: str, paths: list[Path], staged: Path) -> None:
        """Copy one image with its cleaned labels, or record why it is excluded."""
        image = paths[0]
        label = self.source / "labels" / f"{image_id}.txt"
        if len(paths) > 1:
            return self.exclude(image_id, "ambiguous_match")
        if f"images/{image.name}" in self.image_errors:
            return self.exclude(image_id, self.image_errors[f"images/{image.name}"])
        if not label.is_file():
            return self.exclude(image_id, "missing_annotation")
        try:
            text = label.read_text(encoding="utf-8-sig")
        except (UnicodeError, OSError):
            return self.exclude(image_id, "unreadable_annotation")
        rows = self.clean_rows(image_id, text)
        if rows is None:
            return self.exclude(image_id, "annotation_requires_manual_review")
        shutil.copy2(image, staged / "images")
        (staged / "labels" / label.name).write_text(
            "".join(f"{row}\n" for row in rows), encoding="utf-8"
        )

    def clean_rows(self, image_id: str, text: str) -> list[str] | None:
        """Fix the rows of a label file, or return None if one needs a human."""
        rows: list[str] = []
        fixes: list[dict[str, Any]] = []
        seen: set[Box] = set()
        for line, original in enumerate(text.splitlines(), 1):
            row = original.strip()
            if not row:
                continue
            box = self.parse_row(row)
            if box is None:
                return None
            clipped = not box.is_valid
            if clipped:
                box = box.clip()
                if box is None:
                    return None
                row = box.to_row()
            if box in seen:
                fixes.append(
                    {
                        "action": "remove_duplicate_annotation",
                        "reason": "duplicate_annotation",
                        "line": line,
                    }
                )
                continue
            seen.add(box)
            rows.append(row)
            if clipped:
                fixes.append(
                    {
                        "action": "correct_annotation",
                        "reason": "small_box_out_of_bounds",
                        "line": line,
                        "before": original,
                        "after": row,
                    }
                )
        # Record the fixes only when the whole file could be cleaned.
        for fix in fixes:
            self.record(image_id, **fix)
        return rows

    def record(self, image_id: str, action: str, reason: str, **details: Any) -> None:
        self.operations.append(
            {"image_id": image_id, "action": action, "reason": reason, **details}
        )

    def exclude(self, image_id: str, reason: str) -> None:
        self.record(image_id, "exclude_image", reason)

    def record_unused_labels(self, images: dict[str, list[Path]]) -> None:
        for label in sorted((self.source / "labels").iterdir()):
            if label.suffix != ".txt":
                reason = "invalid_annotation_filename"
            elif label.stem not in images:
                reason = "orphan_annotation"
            else:
                continue
            self.record(label.stem, "exclude_annotation", reason, file=label.name)

    def check_result(self, staged: Path) -> None:
        validator = Validator(staged)
        validator.check()
        if validator.errors:
            raise ValueError(f"Cleaned dataset failed validation: {validator.errors}")

    def count_classes(self, folder: Path) -> dict[str, int]:
        """Count the valid boxes of each class."""
        counts = {str(class_id): 0 for class_id in sorted(self.ids)}
        for path in (folder / "labels").glob("*.txt"):
            try:
                rows = path.read_text(encoding="utf-8-sig").splitlines()
            except (UnicodeError, OSError):
                continue
            for row in rows:
                box = self.parse_row(row)
                if box is not None and box.is_valid:
                    counts[str(box.class_id)] += 1
        return counts

    def build_report(
        self,
        images: dict[str, list[Path]],
        errors: list[ValidationError],
        staged: Path,
    ) -> dict[str, Any]:
        before = sum(map(len, images.values()))
        after = len(list((staged / "images").iterdir()))
        fixed = {
            op["image_id"]
            for op in self.operations
            if op["action"] in ("correct_annotation", "remove_duplicate_annotation")
        }
        return {
            "dataset": self.source.as_posix(),
            "output_dataset": self.output.as_posix(),
            "summary": {
                "total_images_before": before,
                "total_images_after": after,
                "excluded_images": before - after,
                "corrected_annotation_files": len(fixed),
            },
            "class_distribution_before": self.count_classes(self.source),
            "class_distribution_after": self.count_classes(staged),
            "errors_before": [error.to_dict() for error in errors],
            "operation_counts": dict(
                sorted(Counter(op["reason"] for op in self.operations).items())
            ),
            "operations": self.operations,
        }

    def replace_output(self, staged: Path, backup: Path) -> None:
        """Swap in the new dataset, restoring the old one if the swap fails."""
        if self.output.exists():
            self.output.rename(backup)
        try:
            staged.rename(self.output)
        finally:
            if backup.exists() and not self.output.exists():
                backup.rename(self.output)

    def save_report(self, report: dict[str, Any]) -> None:
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(report, indent=2, ensure_ascii=False)
        self.report_path.write_text(text + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Clean a flat YOLO dataset, replacing any previous output."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        report = DatasetCleaner(args.input, args.output, args.report).run()
    except (ValueError, OSError) as exc:
        print(f"Cleaning failed: {exc}", file=sys.stderr)
        return 1
    print(f"Cleaning complete: {report['summary']}. Report: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
