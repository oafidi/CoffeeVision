"""Create a cleaned copy of a flat YOLO dataset using a validation report."""

import argparse
import json
import math
import re
import shutil
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import yaml

from .validate import (
    DEFAULT_TOLERANCE,
    check_box,
    check_image,
    class_ids,
    validate_dataset,
)

# Only clip very small overshoots at the image edge (normalized coordinates).
MAX_EDGE_OVERSHOOT = 0.0001


def read_corrections(path: Path | None, ids: set[int]) -> dict[str, list[str]]:
    """Read optional, manually verified complete label files keyed by image ID."""
    if path is None:
        return {}
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("annotations"), dict):
        # Malformed file content, not a caller passing the wrong type.
        raise ValueError("Corrections must contain an 'annotations' mapping")  # noqa: TRY004
    result = {}
    for image_id, rows in config["annotations"].items():
        if not isinstance(image_id, str) or not re.fullmatch(
            r"[A-Za-z0-9_-]+", image_id
        ):
            raise ValueError(
                "Correction IDs must be simple filenames without extensions"
            )
        if not isinstance(rows, list) or not all(isinstance(row, str) for row in rows):
            raise ValueError(f"Expected a list of YOLO rows for {image_id}")
        seen = set()
        for row in rows:
            values = parse_row(row, ids)
            if values is None or list(check_box(*values[1:], DEFAULT_TOLERANCE)):
                raise ValueError(f"Invalid manual annotation for {image_id}: {row}")
            if values in seen:
                raise ValueError(f"Duplicate manual annotation for {image_id}")
            seen.add(values)
        result[image_id] = rows
    return result


def parse_row(row: str, ids: set[int]) -> tuple[int, float, float, float, float] | None:
    fields = row.split()
    if len(fields) != 5 or not re.fullmatch(r"[0-9]+", fields[0]):
        return None
    try:
        values = tuple(float(field) for field in fields[1:])
        if int(fields[0]) not in ids or not all(map(math.isfinite, values)):
            return None
        return (int(fields[0]), *values)
    except ValueError:
        return None


def clip_small_box(
    values: tuple[int, float, float, float, float],
) -> tuple[int, float, float, float, float] | None:
    """Intersect a box with the image only for small, nondegenerate edge errors."""
    cls, x, y, w, h = values
    if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
        return None
    left, right, top, bottom = x - w / 2, x + w / 2, y - h / 2, y + h / 2
    excess = max(0.0, -left, right - 1, -top, bottom - 1)
    if not 0 < excess <= MAX_EDGE_OVERSHOOT:
        return None
    left, right = max(0.0, left), min(1.0, right)
    top, bottom = max(0.0, top), min(1.0, bottom)
    if left >= right or top >= bottom:
        return None
    return cls, (left + right) / 2, (top + bottom) / 2, right - left, bottom - top


def clean_rows(
    text: str, ids: set[int], image_id: str
) -> tuple[list[str] | None, list[dict[str, Any]]]:
    """Clean rows, returning None when any annotation needs manual review."""
    rows: list[str] = []
    operations: list[dict[str, Any]] = []
    seen = set()
    seen_original = set()
    for line, row in enumerate(text.splitlines(), 1):
        if not row.strip():
            continue
        values = parse_row(row, ids)
        if values is None:
            return None, []
        if values in seen_original:
            operations.append(
                {
                    "image_id": image_id,
                    "line": line,
                    "action": "remove_duplicate_annotation",
                    "reason": "duplicate_annotation",
                }
            )
            continue
        seen_original.add(values)
        correction = None
        if list(check_box(*values[1:], DEFAULT_TOLERANCE)):
            clipped = clip_small_box(values)
            if clipped is None or list(check_box(*clipped[1:], DEFAULT_TOLERANCE)):
                return None, []
            values = clipped
            row = f"{values[0]} " + " ".join(format(v, ".17g") for v in values[1:])
            correction = {
                "image_id": image_id,
                "line": line,
                "action": "correct_annotation",
                "reason": "small_box_out_of_bounds",
                "before": text.splitlines()[line - 1],
                "after": row,
            }
        if values in seen:
            operations.append(
                {
                    "image_id": image_id,
                    "line": line,
                    "action": "remove_duplicate_annotation",
                    "reason": "duplicate_annotation",
                }
            )
            continue
        seen.add(values)
        if correction:
            operations.append(correction)
        rows.append(row.strip())
    return rows, operations


def count_classes(folder: Path, ids: set[int]) -> dict[str, int]:
    counts = Counter({str(cls): 0 for cls in sorted(ids)})
    for path in sorted((folder / "labels").glob("*.txt")):
        try:
            for row in path.read_text(encoding="utf-8-sig").splitlines():
                values = parse_row(row, ids)
                if values is not None and not list(
                    check_box(*values[1:], DEFAULT_TOLERANCE)
                ):
                    counts[str(values[0])] += 1
        except (UnicodeError, OSError):
            continue
    return dict(counts)


def clean_dataset(
    source: Path,
    validation_report: Path,
    output: Path,
    report_path: Path,
    corrections_path: Path | None = None,
) -> dict[str, Any]:
    source, output, report_path = (
        source.resolve(),
        output.resolve(),
        report_path.resolve(),
    )
    validation_report = validation_report.resolve()
    if not source.is_dir() or not (source / "classes.yaml").is_file():
        raise ValueError("Input must contain classes.yaml, images and labels")
    if (
        output.exists()
        or output.is_relative_to(source)
        or source.is_relative_to(output)
    ):
        raise ValueError("Output must be a new directory outside the input")
    if (
        report_path.is_relative_to(source)
        or report_path.is_relative_to(output)
        or report_path == validation_report
        or (corrections_path and report_path == corrections_path.resolve())
    ):
        raise ValueError(
            "Report must be outside the datasets and distinct from input files"
        )
    config = yaml.safe_load((source / "classes.yaml").read_text(encoding="utf-8-sig"))
    ids = class_ids(config)
    corrections = read_corrections(corrections_path, ids)
    saved = json.loads(validation_report.read_text(encoding="utf-8"))
    if Path(saved["dataset"]).resolve() != source:
        raise ValueError("Validation report belongs to a different dataset")
    # Check that the supplied report still describes the current validation results.
    current = validate_dataset(source, saved["tolerance"])
    for key in ("status", "summary", "error_counts", "errors"):
        if saved[key] != current[key]:
            raise ValueError("Validation report is stale. Run validation again")
    if any(
        e["type"]
        in {"missing_config", "invalid_config", "missing_directory", "missing_split"}
        for e in current["errors"]
    ):
        raise ValueError("Fix dataset configuration and directory errors first")
    images_dir, labels_dir = source / "images", source / "labels"
    if any(p.is_dir() for folder in (images_dir, labels_dir) for p in folder.iterdir()):
        raise ValueError("This cleaner expects flat images/ and labels/ directories")
    images: dict[str, list[Path]] = {}
    for path in sorted(images_dir.iterdir()):
        if path.is_file():
            images.setdefault(path.stem, []).append(path)
    unknown = corrections.keys() - images.keys()
    if unknown:
        raise ValueError(f"Corrections refer to unknown images: {sorted(unknown)}")
    operations: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    errors_by_id: dict[str, list[dict[str, Any]]] = {}
    for error in current["errors"]:
        if "image_id" in error:
            errors_by_id.setdefault(error["image_id"], []).append(error)

    def exclude(image_id: str, reason: str) -> None:
        operations.append(
            {"image_id": image_id, "action": "exclude_image", "reason": reason}
        )
        unresolved.append({"image_id": image_id, "reason": reason})

    before_classes = count_classes(source, ids)
    output.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        cleaned = Path(staging) / "dataset"
        (cleaned / "images").mkdir(parents=True)
        (cleaned / "labels").mkdir()
        shutil.copy2(source / "classes.yaml", cleaned / "classes.yaml")
        for image_id, pictures in sorted(images.items()):
            label = labels_dir / f"{image_id}.txt"
            if len(pictures) != 1:
                exclude(image_id, "ambiguous_match")
                continue
            image = pictures[0]
            image_errors = list(check_image(image))
            if image_errors:
                exclude(image_id, image_errors[0][0])
                continue
            if image_id in corrections:
                rows = corrections[image_id]
                changes = [
                    {
                        "image_id": image_id,
                        "action": "correct_annotation",
                        "reason": "manual_verified_replacement",
                    }
                ]
            elif not label.is_file():
                exclude(image_id, "missing_annotation")
                continue
            else:
                try:
                    text = label.read_text(encoding="utf-8-sig")
                except (UnicodeError, OSError):
                    exclude(image_id, "unreadable_annotation")
                    continue
                rows, changes = clean_rows(text, ids, image_id)
                if rows is None:
                    exclude(image_id, "annotation_requires_manual_review")
                    continue
            shutil.copy2(image, cleaned / "images" / image.name)
            (cleaned / "labels" / label.name).write_text(
                "".join(row + "\n" for row in rows), encoding="utf-8"
            )
            operations.extend(changes)
        for label in sorted(labels_dir.iterdir()):
            if label.is_file() and label.stem not in images:
                operations.append(
                    {
                        "file": f"labels/{label.name}",
                        "action": "exclude_annotation",
                        "reason": "orphan_annotation",
                    }
                )
        # Validate the staged copy before publishing it.
        after = validate_dataset(cleaned)
        if after["status"] != "passed":
            raise ValueError(
                f"Cleaned dataset failed validation: {after['error_counts']}"
            )
        after_classes = count_classes(cleaned, ids)
        counts = Counter(op["reason"] for op in operations)
        report = {
            "input_dataset": source.as_posix(),
            "output_dataset": output.as_posix(),
            "summary": {
                "total_images_before": sum(map(len, images.values())),
                "total_images_after": after["summary"]["total_images"],
                "excluded_images": sum(map(len, images.values()))
                - after["summary"]["total_images"],
                "corrected_annotation_files": len(
                    {
                        op["image_id"]
                        for op in operations
                        if op["action"]
                        in {"correct_annotation", "remove_duplicate_annotation"}
                    }
                ),
            },
            "class_distribution_before": before_classes,
            "class_distribution_after": after_classes,
            "class_distribution_note": "Counts of structurally valid rows with known classes",
            "operation_counts": dict(sorted(counts.items())),
            "operations": operations,
            "unresolved_errors": unresolved,
            "validation_status": after["status"],
        }
        cleaned.rename(output)
    # Write the report atomically. The cleaned dataset remains available if writing fails.
    from .validate import write_report

    write_report({**report, "dataset": source.as_posix()}, report_path)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Clean a flat YOLO dataset into a new directory."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--validation-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument(
        "--corrections", type=Path, help="Optional YAML with verified annotations"
    )
    args = parser.parse_args(argv)
    try:
        report = clean_dataset(
            args.input,
            args.validation_report,
            args.output,
            args.report,
            args.corrections,
        )
    except (ValueError, OSError, KeyError, TypeError, yaml.YAMLError) as exc:
        print(f"Cleaning failed: {exc}", file=sys.stderr)
        return 1
    print(f"Cleaning complete: {report['summary']}. Report: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
