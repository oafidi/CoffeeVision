"""Save the config, the scores and the charts of a run in MLflow."""

import argparse
import hashlib
import json
from pathlib import Path

import mlflow
import pandas as pd
import yaml

EXPERIMENT = "/coffee_vision"


def flatten(config: dict, prefix: str = "") -> dict:
    """Turn {"training": {"epochs": 100}} into {"training.epochs": 100}."""
    values = {}
    for key, value in config.items():
        if isinstance(value, dict):
            values.update(flatten(value, f"{prefix}{key}."))
        else:
            values[f"{prefix}{key}"] = value
    return values


def data_version(data: Path) -> dict:
    """Return the hashes that identify the images and the split."""
    clean = yaml.safe_load((data / "clean.dvc").read_text())
    return {
        "data.clean": clean["outs"][0]["md5"],
        "data.splits": hashlib.md5(
            (data / "metadata/splits.csv").read_bytes()
        ).hexdigest(),
    }


def save_run(
    run_name: str,
    config: dict,
    results: Path,
    tags: dict,
    data: Path = Path("data"),
) -> str:
    """Save one run and return its MLflow id.

    `results` is the folder with scores.json, and maybe history.csv and charts.
    """
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(tags)
        mlflow.log_params(flatten(config) | data_version(data))
        mlflow.log_metrics(json.loads((results / "scores.json").read_text()))
        if (results / "history.csv").exists():
            log_history(pd.read_csv(results / "history.csv"))
        for chart in sorted(results.glob("*.png")):
            mlflow.log_artifact(str(chart), "charts")
        mlflow.log_dict(config, "config.yaml")
    return run.info.run_id


def log_history(history: pd.DataFrame) -> None:
    """Save each epoch, so MLflow draws the curves.

    The names start with "epoch/", to keep them apart from the final scores.
    """
    for row in history.to_dict("records"):
        epoch = int(row.pop("epoch"))
        values = {f"epoch/{name}": x for name, x in row.items() if pd.notna(x)}
        mlflow.log_metrics(values, step=epoch)


def is_saved(kernel: str) -> bool:
    """Tell if this Kaggle run is already in MLflow, for example after a re-run on GitHub.

    A run that stopped in the middle does not count, so it is saved again.
    """
    experiment = mlflow.set_experiment(EXPERIMENT)
    runs = mlflow.MlflowClient().search_runs(
        [experiment.experiment_id],
        f"tags.kernel = '{kernel}' and attributes.status = 'FINISHED'",
        max_results=1,
    )
    return len(runs) > 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Save the results of a Kaggle run in MLflow."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--results", type=Path, required=True)
    for name in ("run-name", "commit", "member", "kernel"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()

    if is_saved(args.kernel):
        print("This run is already in MLflow")
        return
    save_run(
        args.run_name,
        yaml.safe_load(args.config.read_text()),
        args.results,
        {"commit": args.commit, "member": args.member, "kernel": args.kernel},
    )
    print("Saved in MLflow")


if __name__ == "__main__":
    main()
