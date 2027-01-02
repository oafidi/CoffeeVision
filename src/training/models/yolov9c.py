"""YOLOv9c, our CNN model, trained with Ultralytics."""

from pathlib import Path
from typing import Any, cast

import albumentations as A
import numpy as np
import pandas as pd

from ..config import Config
from .base import Detector

# Our config chooses the augmentation, so the ones of Ultralytics are turned off.
NO_DEFAULTS = {
    "mosaic": 0,
    "mixup": 0,
    "cutmix": 0,
    "copy_paste": 0,
    "fliplr": 0,
    "flipud": 0,
    "translate": 0,
    "scale": 0,
    "degrees": 0,
    "shear": 0,
    "perspective": 0,
    "hsv_h": 0,
    "hsv_s": 0,
    "hsv_v": 0,
    "multi_scale": 0,
}


class YOLOv9c(Detector):
    def __init__(
        self, optimizer: str, learning_rate: float, weight_decay: float
    ) -> None:
        # Imported here, because the CI does not install it.
        from ultralytics import YOLO, settings

        settings.update(mlflow=False)  # tracking.py already saves the run in MLflow
        self.model = YOLO("yolov9c.pt")
        self.settings = {
            "optimizer": optimizer,
            "lr0": learning_rate,
            "weight_decay": weight_decay,
        }

    def fit(self, data: Path, transforms: A.Compose, config: Config) -> None:
        self.model.train(
            data=str(data / "data.yaml"),
            imgsz=config.image_size,
            epochs=config.training["epochs"],
            patience=config.training["patience"],
            batch=config.training["batch_size"],
            nbs=16,  # update the weights after about 16 images
            # The default, 0.1, is for SGD: it is 100 times too high for AdamW.
            warmup_bias_lr=0,
            seed=config.seed,
            # Keep the empty list: with None, Ultralytics adds its own transforms.
            augmentations=list(transforms.transforms),
            project=str(data.parent.resolve()),
            name="yolov9c",
            exist_ok=True,
            **self.settings,
            **NO_DEFAULTS,
        )
        self.results = data.parent / "yolov9c/results.csv"

    def history(self) -> pd.DataFrame:
        table = pd.read_csv(self.results, skipinitialspace=True)
        parts = ["box_loss", "cls_loss", "dfl_loss"]  # the loss is their sum
        return pd.DataFrame(
            {
                "epoch": table["epoch"],
                "train_loss": table[[f"train/{part}" for part in parts]].sum(axis=1),
                "validation_loss": table[[f"val/{part}" for part in parts]].sum(axis=1),
                "mAP50-95": table["metrics/mAP50-95(B)"],
            }
        )

    def predict(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        results = self.model.predict(
            image[..., ::-1],  # Ultralytics expects BGR
            imgsz=image.shape[0],
            conf=0.001,  # mAP needs all the predictions
            iou=0.7,
            verbose=False,
        )

        boxes = cast(Any, results)[0].boxes
        return (
            boxes.xyxy.cpu().numpy(),
            boxes.cls.cpu().numpy().astype(int),
            boxes.conf.cpu().numpy(),
        )

    def save(self, folder: Path) -> None:
        self.model.save(folder / "best.pt")

    def load(self, folder: Path) -> None:
        from ultralytics import YOLO

        self.model = YOLO(folder / "best.pt")
