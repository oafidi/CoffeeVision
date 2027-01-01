"""Run one experiment on Kaggle and write its results, charts and report.md."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

COMMIT = "__COMMIT__"
BRANCH = "__BRANCH__"
MEMBER = "__MEMBER__"

REPOSITORY = "https://github.com/oafidi/CoffeeVision.git"
CODE = Path("/tmp/coffeevision")
INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")
TRAINING = Path("/tmp/training")


PACKAGES = {"albumentations", "pycocotools", "torchmetrics"}
CHARTS = {
    "map.png": "mAP50-95 per epoch",
    "loss.png": "Loss per epoch",
    "confusion_matrix.png": "Confusion matrix",
}


def get_code():
    subprocess.run(["git", "clone", "--quiet", REPOSITORY, str(CODE)], check=True)
    subprocess.run(["git", "checkout", "--quiet", COMMIT], cwd=CODE, check=True)
    sys.path.insert(0, str(CODE))


def find_dataset():
    """Return the folder of the Kaggle dataset, after checking that it is the right version."""
    version = next(INPUT.rglob("clean.dvc"), None)
    if version is None:
        raise FileNotFoundError(
            "The Kaggle dataset is missing, or it has no clean.dvc file"
        )
    if version.read_text() != (CODE / "data/clean.dvc").read_text():
        raise ValueError("The Kaggle dataset is not the same version as data/clean.dvc")
    return version.parent


def find_images(dataset):
    """Return the folder that has the images and labels folders."""
    for labels in dataset.rglob("labels"):
        if any(labels.glob("*.txt")) and (labels.parent / "images").is_dir():
            return labels.parent
    raise FileNotFoundError("The Kaggle dataset has no images and labels folders")


def install_packages():
    """Install the libraries of the models, but keep the PyTorch of Kaggle.

    Our requirements.txt installs PyTorch without GPU support, for the CI.
    """
    import torch
    import torchvision

    if not torch.cuda.is_available():
        raise RuntimeError("No GPU: check the phone number of the Kaggle account")
    keep = Path("/tmp/keep.txt")
    keep.write_text(
        f"torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\n"
    )
    lines = (CODE / "requirements.txt").read_text().splitlines()
    packages = [line for line in lines if line.split("==")[0] in PACKAGES]
    command = [sys.executable, "-m", "pip", "install", "--quiet", "-c", str(keep)]
    command += ["-r", str(CODE / "requirements-train.txt"), *packages]
    subprocess.run(command, check=True)


def train(clean):
    """Train in a new process, which sees the packages that we just installed."""
    command = [sys.executable, "-m", "src.training.train"]
    command += ["--clean", str(clean), "--output", str(TRAINING)]
    # Kaggle gives two GPUs. We use one, so the times of all runs can be compared.
    env = os.environ | {"CUDA_VISIBLE_DEVICES": "0"}
    subprocess.run(command, cwd=CODE, env=env, check=True)


def write_results(run_name):
    """Copy the model and the files that GitHub downloads, and write report.md.

    The prepared images stay in /tmp: they show faces.
    """
    shutil.copytree(TRAINING / "model", OUTPUT / "model", dirs_exist_ok=True)
    for name in ("scores.json", "history.csv", *CHARTS):
        if (TRAINING / name).exists():
            shutil.copy(TRAINING / name, OUTPUT / name)

    scores = json.loads((OUTPUT / "scores.json").read_text())
    rows = "\n".join(
        f"| {name} | {value if isinstance(value, int) else f'{value:.3f}'} |"
        for name, value in scores.items()
    )
    charts = "\n\n".join(
        f"![{title}]({name})"
        for name, title in CHARTS.items()
        if (OUTPUT / name).exists()
    )
    (OUTPUT / "report.md").write_text(
        f"## Results of `{run_name}`\n\n"
        f"| Score | Value |\n| --- | --- |\n{rows}\n\n"
        "The validation set has only 2 juices, so `AP_juice` is not reliable.\n\n"
        f"{charts}\n\n"
        f"Started by {MEMBER}, commit `{COMMIT[:7]}`.\n"
    )


def main():
    get_code()
    clean = find_images(find_dataset())
    install_packages()
    train(clean)
    write_results(BRANCH.removeprefix("exp/"))


if __name__ == "__main__":
    main()
