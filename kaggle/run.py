"""Run one experiment on Kaggle and write its results: scores.json and report.md."""

import json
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


def train(config, dataset):
    """Return fake scores. Issue #18 replaces this function with the real training."""
    images = sum(
        path.suffix.lower() in {".jpg", ".jpeg", ".png"} for path in dataset.rglob("*")
    )
    if images == 0:
        raise FileNotFoundError("The Kaggle dataset has no images")
    print(f"{images} images found")
    return {"mAP50-95": 0.12, "mAP50": 0.34}


def write_results(run_name, scores):
    """Write the files that GitHub downloads: one for MLflow, one for the pull request."""
    (OUTPUT / "scores.json").write_text(json.dumps(scores))
    rows = "\n".join(f"| {name} | {value:.3f} |" for name, value in scores.items())
    (OUTPUT / "report.md").write_text(
        f"## Results of `{run_name}`\n\n"
        "**Setup test: these scores are fake.**\n\n"
        f"| Score | Value |\n| --- | --- |\n{rows}\n\n"
        f"Started by {MEMBER}, commit `{COMMIT[:7]}`.\n"
    )


def main():
    get_code()

    import yaml

    config = yaml.safe_load((CODE / "configs/config.yaml").read_text())
    scores = train(config, find_dataset())
    write_results(BRANCH.removeprefix("exp/"), scores)


if __name__ == "__main__":
    main()
