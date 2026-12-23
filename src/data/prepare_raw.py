import argparse
import csv
import hashlib
import re
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZipFile

import yaml

SOURCE_COUNT = 721
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def export_folder(source):
    if source.is_dir():
        yield source
        return

    with tempfile.TemporaryDirectory() as tmp, ZipFile(source) as archive:
        root = Path(tmp)
        seen = set()
        for item in archive.infolist():
            target = (root / item.filename).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Unsafe archive entry: {item.filename}")
            if target in seen:
                if target.name == "data.yaml" and target.read_bytes() == archive.read(item):
                    continue
                raise ValueError(f"Conflicting or duplicate archive entry: {item.filename}")
            seen.add(target)
            if not item.is_dir():
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(item) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
        yield root


def read_config(root):
    readme = root / "README.roboflow.txt"
    if readme.exists():
        text = readme.read_text(encoding="utf-8-sig")
        if re.search(
            r"resize(?:d)? to \d+|[2-9]\d* versions? of each source image|"
            r"auto[- ](?:adjust )?contrast|adaptive equalization",
            text,
            re.IGNORECASE,
        ):
            raise ValueError("Roboflow README reports preprocessing or augmentation.")

    darknet_files = sorted(root.glob("*/_darknet.labels"))
    if darknet_files:
        classes = [p.read_text(encoding="utf-8-sig").splitlines() for p in darknet_files]
        if not classes[0] or not all(classes[0]) or any(c != classes[0] for c in classes):
            raise ValueError("Missing or inconsistent Darknet class names across partitions")
        return dict(enumerate(classes[0]))

    config = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8-sig"))
    source = config.get("roboflow", {})
    if source.get("project") == "coffee-cups-counting-jwdpf" and str(source.get("version")) in {
        "1",
        "2",
    }:
        raise ValueError("Published v1 and v2 resize and augment images. Export the originals.")
    names = config["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    if not isinstance(names, dict) or not names:
        raise ValueError("Expected a non-empty class mapping in data.yaml")
    mapping = {int(key): name for key, name in names.items() if str(key).isdecimal()}
    if len(mapping) != len(names) or len(mapping) != int(config.get("nc", len(names))):
        raise ValueError("Inconsistent class IDs or class count in data.yaml")
    return mapping


def collect_pairs(root):
    splits = ["train", "valid", "val", "validation", "test"]
    pairs = []
    darknet = not (root / "data.yaml").exists()
    for split in splits:
        folder = root / split
        if not folder.exists():
            continue
        if darknet:
            images = labels = folder
            if not (folder / "_darknet.labels").is_file():
                raise ValueError(f"Missing _darknet.labels in {folder}")
        else:
            images, labels = folder / "images", folder / "labels"
        if not images.is_dir() or not labels.is_dir():
            raise ValueError(f"Expected images/ and labels/ under {folder}")
        unmatched = set(labels.rglob("*.txt"))
        for image in sorted(images.rglob("*"), key=lambda p: p.as_posix()):
            if image.is_dir() or image.name.startswith("."):
                continue
            if darknet and (image.name == "_darknet.labels" or image.suffix == ".txt"):
                continue
            if image.suffix.lower() not in IMAGE_TYPES:
                raise ValueError(f"Unsupported image file: {image}")
            label = labels / image.relative_to(images).with_suffix(".txt")
            if label not in unmatched:
                raise ValueError(f"Missing or ambiguous annotation for {image}")
            for line in label.read_text(encoding="utf-8-sig").splitlines():
                if line.strip() and len(line.split()) != 5:
                    raise ValueError(
                        f"Expected five fields in {label}. Use YOLO Darknet for detection."
                    )
            unmatched.remove(label)
            pairs.append((image, label))
        if unmatched:
            raise ValueError(f"Orphan annotation: {min(unmatched)}")
    if not pairs:
        raise ValueError("No image/label pairs found in the YOLO export")
    return pairs


def prepare(source, output, expected_count=SOURCE_COUNT):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    if output.is_relative_to(source):
        raise ValueError("Keep the output outside the source export")

    with export_folder(source) as folder:
        configs = list(folder.rglob("data.yaml"))
        darknet_roots = {p.parent.parent for p in folder.rglob("_darknet.labels")}
        if len(configs) + len(darknet_roots) != 1:
            raise ValueError("Provide exactly one YOLO export with _darknet.labels or data.yaml")
        root = configs[0].parent if configs else darknet_roots.pop()
        names = read_config(root)
        pairs = collect_pairs(root)
        if len(pairs) != expected_count:
            raise ValueError(f"Expected {expected_count} source images, found {len(pairs)}")

        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".raw-") as tmp:
            stage = Path(tmp) / "raw"
            (stage / "images").mkdir(parents=True)
            (stage / "labels").mkdir()
            (stage / "classes.yaml").write_text(
                yaml.safe_dump({"names": names}, allow_unicode=True), encoding="utf-8"
            )
            with (stage / "filename_mapping.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["original_path", "new_filename"])
                for i, (image, label) in enumerate(pairs, start=1):
                    stem = f"image_{i:03d}"
                    new_image = stage / "images" / (stem + image.suffix)
                    new_label = stage / "labels" / (stem + ".txt")
                    for original, copy in [(image, new_image), (label, new_label)]:
                        shutil.copyfile(original, copy)
                        if sha256(original) != sha256(copy):
                            raise OSError(f"Copy verification failed for {original}")
                    writer.writerow([image.relative_to(root).as_posix(), new_image.name])
            stage.rename(output)
    return len(pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Merge a native-resolution Roboflow YOLO export without rewriting its contents."
    )
    parser.add_argument("--input", required=True, type=Path, help="ZIP or extracted YOLO folder")
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    count = prepare(args.input, args.output)
    print(f"Verified {count} image/label pairs in {args.output}")
