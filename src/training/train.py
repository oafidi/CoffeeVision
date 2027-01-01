"""Train the model chosen in configs/config.yaml."""

import argparse
import random
import time
from pathlib import Path

import numpy as np

from .augment import build_transforms
from .config import Config
from .dataset import TrainingDataset
from .evaluate import confusion_matrix, evaluate
from .models import Detector, create_model
from .report import best_epoch, save_report


def train(config: Config, clean: Path, splits: Path, output: Path) -> Detector:
    """Prepare the images, train the model, then save it with its scores and charts."""
    random.seed(config.seed)
    np.random.seed(config.seed)
    model = create_model(config)
    data = TrainingDataset(config, clean, splits).prepare(output / "dataset")
    start = time.perf_counter()
    model.fit(data, build_transforms(config.to_dict(), config.seed), config)
    minutes = (time.perf_counter() - start) / 60
    folder = output / "model"
    folder.mkdir(parents=True, exist_ok=True)
    model.save(folder)
    scores = evaluate(model, data / "valid")
    scores["training_minutes"] = minutes
    history = model.history()
    if not history.empty:
        scores["best_epoch"] = best_epoch(history)
        scores["epochs"] = len(history)
    save_report(output, scores, history, confusion_matrix(model, data / "valid"))
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--clean", type=Path, default=Path("data/clean"))
    parser.add_argument("--splits", type=Path, default=Path("data/metadata/splits.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/training"))
    args = parser.parse_args()
    train(Config.load(args.config), args.clean, args.splits, args.output)
    print(f"Model saved in {args.output / 'model'}")
    print(f"Scores and charts saved in {args.output}")


if __name__ == "__main__":
    main()
