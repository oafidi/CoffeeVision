"""Train the model chosen in configs/config.yaml."""

import argparse
import json
import random
from pathlib import Path

import numpy as np

from .augment import build_transforms
from .config import Config
from .dataset import TrainingDataset
from .evaluate import evaluate
from .models import Detector, create_model


def train(config: Config, clean: Path, splits: Path, output: Path) -> Detector:
    """Prepare the images, train the model, then save it with its scores."""
    random.seed(config.seed)
    np.random.seed(config.seed)
    model = create_model(config)
    data = TrainingDataset(config, clean, splits).prepare(output / "dataset")
    model.fit(data, build_transforms(config.to_dict(), config.seed), config)
    folder = output / "model"
    folder.mkdir(parents=True, exist_ok=True)
    model.save(folder)
    scores = evaluate(model, data / "valid")
    (output / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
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
    print(f"Scores saved in {args.output / 'scores.json'}")


if __name__ == "__main__":
    main()
