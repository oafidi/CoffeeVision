"""The methods that every model must have."""

from abc import ABC, abstractmethod
from pathlib import Path

import albumentations as A
import numpy as np
import pandas as pd

from ..config import Config

HISTORY = ["epoch", "train_loss", "validation_loss", "mAP50-95"]


class Detector(ABC):
    """A drink detector. Its settings in config.yaml are given to __init__."""

    @abstractmethod
    def fit(self, data: Path, transforms: A.Compose, config: Config) -> None:
        """Train on data/train and choose the best epoch on data/valid.

        `data` is in YOLO format and has a data.yaml file. Copy-paste is already done.
        `transforms` has the geometric and photometric changes, for train images only.
        Give `config.seed` to the library that trains the model.
        """

    @abstractmethod
    def predict(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the boxes, labels and confidences found in an RGB image.

        Boxes are [x1, y1, x2, y2] in pixels. Labels follow the order of CLASS_NAMES.
        """

    @abstractmethod
    def save(self, folder: Path) -> None:
        """Save the trained model in this folder."""

    @abstractmethod
    def load(self, folder: Path) -> None:
        """Load a model saved with `save`."""

    def history(self) -> pd.DataFrame:
        """Return one row per epoch, after `fit`.

        The columns are the ones of HISTORY. Epochs start at 1, and the mAP is
        calculated by the library of the model. A model that is not trained in epochs
        keeps this empty table.
        """
        return pd.DataFrame(columns=HISTORY)
