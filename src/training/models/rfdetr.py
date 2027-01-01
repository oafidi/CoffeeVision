"""RF-DETR Small, our transformer model."""

import shutil
from pathlib import Path
from typing import Any, cast

import albumentations as A
import numpy as np
import pandas as pd

from ..augment import CLASS_NAMES
from ..config import Config
from .base import Detector


def to_rfdetr(transforms: A.Compose) -> dict[str, dict]:
    """Turn our transforms into the format of RF-DETR: {name: settings}."""
    return {
        type(t).__name__: {**t.get_transform_init_args(), "p": t.p}
        for t in cast(Any, transforms.transforms)
    }


class RFDETRSmallDetector(Detector):
    def __init__(
        self, learning_rate: float, lr_encoder: float, weight_decay: float
    ) -> None:
        from rfdetr import RFDETRSmall  # here, because the CI does not install it

        self.model = RFDETRSmall()
        self.settings = {
            "lr": learning_rate,
            "lr_encoder": lr_encoder,
            "weight_decay": weight_decay,
        }

    def fit(self, data: Path, transforms: A.Compose, config: Config) -> None:
        batch = config.training["batch_size"]
        output = data.parent / "rfdetr_small"
        self.model.train(
            dataset_dir=str(data),
            output_dir=str(output),
            resolution=config.image_size,
            epochs=config.training["epochs"],
            batch_size=batch,
            # Update the weights after about 16 images, like YOLOv9c.
            grad_accum_steps=max(1, 16 // batch),
            early_stopping=True,
            early_stopping_patience=config.training["patience"],
            early_stopping_min_delta=0,
            seed=config.seed,
            # Keep the empty dict: with None, RF-DETR adds its own transforms.
            aug_config=to_rfdetr(transforms),
            augmentation_backend="albumentations",
            multi_scale=False,  # these two also resize the images at random
            scale_jitter=False,
            tensorboard=False,
            compute_val_loss=True,  # for the loss chart
            **self.settings,
        )
        self.checkpoint = output / "checkpoint_best_total.pth"
        self.metrics = output / "metrics.csv"

    def history(self) -> pd.DataFrame:
        # Each epoch has several rows, and each row has only some of the values.
        table = pd.read_csv(self.metrics).groupby("epoch").last().reset_index()
        return pd.DataFrame(
            {
                "epoch": table["epoch"] + 1,  # RF-DETR starts at 0
                "train_loss": table["train/loss"],
                "validation_loss": table["val/loss"],
                "mAP50-95": table["val/mAP_50_95"],
            }
        ).dropna(subset=["train_loss", "mAP50-95"])

    def predict(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        results = self.model.predict(
            image,  # RF-DETR expects RGB
            threshold=0.001,  # mAP needs all the predictions
            shape=image.shape[:2],
            include_source_image=False,
        )
        # Any: the types of RF-DETR also cover lists of images, but we send only one.
        found = cast(Any, results)
        keep = found.class_id < len(CLASS_NAMES)  # remove the "no object" class
        return found.xyxy[keep], found.class_id[keep], found.confidence[keep]

    def save(self, folder: Path) -> None:
        shutil.copy(self.checkpoint, folder / "best.pth")

    def load(self, folder: Path) -> None:
        from rfdetr import RFDETRSmall

        self.checkpoint = folder / "best.pth"
        self.model = RFDETRSmall.from_checkpoint(self.checkpoint)
