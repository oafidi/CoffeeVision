import argparse
import json
import os
import time
from pathlib import Path
from urllib.request import urlopen, urlretrieve
from zipfile import ZipFile

import yaml

# Roboflow dataset to download.
WORKSPACE = "omars-workspace-nimdt"
PROJECT = "coffee-cups-counting-jwdpf-qazei"
VERSION = 1

ZIP_PATH = Path("data/source/coffee-cups-raw.darknet.zip")


def read_api_key() -> str:
    """Read ROBOFLOW_API_KEY from the environment, or from the .env file."""
    if "ROBOFLOW_API_KEY" not in os.environ and Path(".env").is_file():
        for line in Path(".env").read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "ROBOFLOW_API_KEY":
                return value.strip().strip("\"'")
    return os.environ["ROBOFLOW_API_KEY"]


def download(target: Path = ZIP_PATH) -> Path:
    """Download the dataset ZIP from Roboflow in YOLO Darknet format."""
    url = f"https://api.roboflow.com/{WORKSPACE}/{PROJECT}/{VERSION}/darknet"
    while True:
        with urlopen(f"{url}?api_key={read_api_key()}", timeout=60) as response:
            export = json.load(response).get("export")
        if export:
            break
        print("Roboflow is preparing the ZIP...")
        time.sleep(5)
    target.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading the dataset...", flush=True)
    urlretrieve(export["link"], target)
    return target


def prepare(zip_path: Path, output: Path) -> int:
    """Merge the splits, rename the files and return the number of images."""
    (output / "images").mkdir(parents=True)
    (output / "labels").mkdir()
    with ZipFile(zip_path) as archive:
        files = sorted(archive.namelist())
        images = [
            name
            for split in ("train", "valid", "test")
            for name in files
            if name.startswith(f"{split}/") and name.endswith((".jpg", ".jpeg", ".png"))
        ]
        for i, name in enumerate(images, start=1):
            image, new_name = Path(name), f"image_{i:03d}"
            label = image.with_suffix(".txt").as_posix()
            (output / "images" / f"{new_name}{image.suffix}").write_bytes(
                archive.read(name)
            )
            (output / "labels" / f"{new_name}.txt").write_bytes(archive.read(label))
        classes = archive.read("train/_darknet.labels").decode().splitlines()

    with (output / "classes.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump({"names": dict(enumerate(classes))}, f)
    return len(images)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download and organize the raw dataset."
    )
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists")
    print(f"Prepared {prepare(download(), args.output)} images in {args.output}")
