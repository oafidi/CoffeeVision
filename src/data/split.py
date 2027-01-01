"""Split whole image groups into train, validation and test sets."""

import argparse
import csv
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .box import Box
from .validate import FORMATS

SPLITS = ("train", "val", "test")
RATIOS = np.array([0.70, 0.15, 0.15])


def read_rows(path: Path, columns: set[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise ValueError(f"Missing file: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not columns <= set(reader.fieldnames or ()):
            raise ValueError(f"Missing columns {sorted(columns)} in {path}")
        return list(reader)


class GroupBuilder:
    """Group adjacent timestamps and attach untimed images to their best match."""

    def build(
        self,
        image_ids: set[str],
        timestamps: dict[str, datetime],
        pairs: list[tuple[str, str, float]],
    ) -> dict[str, int]:
        parent = {key: key for key in image_ids}

        def root(key: str) -> str:
            while parent[key] != key:
                parent[key] = parent[parent[key]]
                key = parent[key]
            return key

        def join(a: str, b: str) -> None:
            a, b = root(a), root(b)
            if a != b:
                parent[max(a, b)] = min(a, b)

        if not timestamps.keys() <= image_ids:
            raise ValueError("Timestamps contain unknown image IDs")
        ordered = sorted(timestamps, key=lambda key: (timestamps[key], key))
        for a, b in pairwise(ordered):
            if (timestamps[b] - timestamps[a]).total_seconds() < 30:
                join(a, b)

        best: dict[str, tuple[float, str]] = {}
        for a, b, score in pairs:
            if a not in image_ids or b not in image_ids:
                raise ValueError(f"Unknown image in pair: {a}, {b}")
            if a == b or not np.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"Invalid pair: {a}, {b}, {score}")
            for source, target in ((a, b), (b, a)):
                if source not in timestamps:
                    candidate = (score, target)
                    if source not in best or candidate > best[source]:
                        best[source] = candidate
        for source, (_, target) in sorted(best.items()):
            join(source, target)
        roots = sorted({root(key) for key in image_ids})
        numbers = {key: i for i, key in enumerate(roots)}
        return {key: numbers[root(key)] for key in sorted(image_ids)}


class DatasetSplitter:
    """Search seeded group assignments using image and object counts."""

    def __init__(self, seed: int = 42, trials: int = 20000):
        self.seed = seed
        self.trials = trials

    def assign(
        self,
        groups: dict[str, int],
        objects: dict[str, Counter],
        cameras: dict[str, str],
    ) -> dict[int, str]:
        group_ids = sorted(set(groups.values()))
        if len(group_ids) < 3:
            raise ValueError("At least three groups are required")
        classes = sorted({c for counts in objects.values() for c in counts})
        camera_names = sorted(set(cameras.values()))
        indexes = {g: i for i, g in enumerate(group_ids)}
        # Columns hold image count, class counts and camera counts.
        stats = np.zeros((len(group_ids), 1 + len(classes) + len(camera_names)))
        for key, group in groups.items():
            row = stats[indexes[group]]
            row[0] += 1
            for i, cls in enumerate(classes, 1):
                row[i] += objects[key][cls]
            if key in cameras:
                row[1 + len(classes) + camera_names.index(cameras[key])] += 1
        totals = stats.sum(axis=0)
        largest = int(stats[:, 0].argmax())
        rng = np.random.default_rng(self.seed)
        best_score, best = float("inf"), None
        # The largest group always belongs to training.
        for _ in range(self.trials):
            assignment = rng.choice(3, size=len(group_ids), p=RATIOS)
            assignment[largest] = 0
            counts = np.stack([stats[assignment == s].sum(axis=0) for s in range(3)])
            if np.any(counts[:, 0] == 0):
                continue
            camera_counts = counts[1:, 1 + len(classes) :]
            missing_cameras = np.count_nonzero(camera_counts == 0)
            error = np.abs(counts - RATIOS[:, None] * totals) / np.maximum(totals, 1)
            score = float(error[:, 0].sum() * 3 + error[:, 1:].sum())
            score += 100 * missing_cameras
            if score < best_score:
                best_score, best = score, assignment.copy()
        if best is None:
            raise ValueError("Could not allocate three non-empty sets")
        return {g: SPLITS[int(best[i])] for i, g in enumerate(group_ids)}

    @staticmethod
    def load_objects(dataset: Path) -> tuple[set[str], dict[str, Counter]]:
        folder = dataset / "images"
        if not folder.is_dir() or not (dataset / "labels").is_dir():
            raise ValueError(f"Missing images or labels directory in {dataset}")
        paths = [
            p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in FORMATS
        ]
        ids = {p.stem for p in paths}
        if not ids or len(ids) != len(paths):
            raise ValueError("No images or duplicate image IDs")
        objects = {}
        for key in sorted(ids):
            label = dataset / "labels" / f"{key}.txt"
            if not label.is_file():
                raise ValueError(f"Missing file: {label}")
            objects[key] = Counter(
                Box.parse(line).class_id
                for line in label.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        return ids, objects

    def run(
        self,
        dataset: Path,
        timestamps_path: Path,
        pairs_path: Path,
        output: Path,
        camera_labels: Path | None = None,
    ) -> None:
        ids, objects = self.load_objects(dataset)
        if output.suffix.lower() != ".csv" or output.resolve().is_relative_to(
            dataset.resolve()
        ):
            raise ValueError("Choose a CSV output outside the dataset")
        if output.resolve() in {timestamps_path.resolve(), pairs_path.resolve()} or (
            camera_labels and output.resolve() == camera_labels.resolve()
        ):
            raise ValueError("Output must not replace an input")
        rows = read_rows(timestamps_path, {"image_id", "timestamp"})
        if (
            len({r["image_id"] for r in rows}) != len(rows)
            or {r["image_id"] for r in rows} != ids
        ):
            raise ValueError("Timestamps must contain every image ID exactly once")
        times = {
            r["image_id"]: datetime.fromisoformat(r["timestamp"])
            for r in rows
            if r["timestamp"] and r.get("status") != "doubtful"
        }
        pairs = [
            (r["image_a"], r["image_b"], float(r["score"]))
            for r in read_rows(pairs_path, {"image_a", "image_b", "score"})
        ]
        groups = GroupBuilder().build(ids, times, pairs)
        cameras = {}
        if camera_labels:
            known = read_rows(camera_labels, {"timestamp", "camera"})
            by_date = defaultdict(set)
            for row in known:
                by_date[datetime.fromisoformat(row["timestamp"]).date()].add(
                    row["camera"]
                )
            for key, time in times.items():
                names = by_date.get(time.date(), set())
                if len(names) == 1:
                    cameras[key] = next(iter(names))
        assignment = self.assign(groups, objects, cameras)
        output.parent.mkdir(parents=True, exist_ok=True)
        temp = None
        try:
            with NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                dir=output.parent,
                suffix=".tmp",
                delete=False,
            ) as stream:
                temp = Path(stream.name)
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(["image_id", "group", "split"])
                for key, group in groups.items():
                    writer.writerow([key, group, assignment[group]])
            os.replace(temp, output)
        finally:
            if temp:
                temp.unlink(missing_ok=True)
        for split in SPLITS:
            members = [
                key for key, group in groups.items() if assignment[group] == split
            ]
            counts = sum((objects[key] for key in members), Counter())
            camera_counts = Counter(cameras[key] for key in members if key in cameras)
            print(
                f"{split}: {len(members)} images, {len({groups[k] for k in members})} groups, "
                f"objects {dict(sorted(counts.items()))}, cameras {dict(camera_counts)}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "timestamps", "pairs", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--camera-labels", type=Path, default=Path("data/annotations/clock_labels.csv")
    )
    args = parser.parse_args()
    try:
        DatasetSplitter(args.seed).run(
            args.dataset, args.timestamps, args.pairs, args.output, args.camera_labels
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"Split failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
