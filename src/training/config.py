"""Read configs/config.yaml and check it before the training starts."""

from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from .augment import TECHNIQUES, CopyPaste, build_transforms


@dataclass
class Config:
    model: str
    image_size: int
    seed: int
    training: dict
    models: dict
    augmentation: list
    augmentations: dict

    @classmethod
    def load(cls, path: Path) -> "Config":
        """Read the file, or raise ValueError with the reason it is wrong."""
        values = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        names = set(cls.__dataclass_fields__)
        if not isinstance(values, dict) or set(values) != names:
            found = set(values) if isinstance(values, dict) else set()
            raise ValueError(
                f"Wrong config: missing {sorted(names - found)}, "
                f"unknown {sorted(found - names)}"
            )
        config = cls(**values)
        config.check()
        return config

    def check(self) -> None:
        """Raise ValueError at the first wrong value."""
        for name in ("training", "models", "augmentations"):
            require(isinstance(getattr(self, name), dict), f"{name} must have settings")
        require(is_count(self.seed, 0), f"seed must be 0 or more, got {self.seed}")
        require(
            is_count(self.image_size) and self.image_size % 32 == 0,
            f"image_size must be a multiple of 32, got {self.image_size}",
        )
        names = {"epochs", "patience", "batch_size"}
        require(set(self.training) == names, f"training must have {sorted(names)}")
        for name, value in self.training.items():
            require(is_count(value), f"{name} must be a whole number above 0: {value}")
        self._check_model()
        self._check_augmentation()

    def _check_model(self) -> None:
        models = sorted(self.models)
        require(
            self.model in self.models,
            f"Unknown model: {self.model}. Choose from {models}",
        )
        settings = self.models[self.model]
        require(isinstance(settings, dict), f"models.{self.model} must have settings")
        for name, value in settings.items():
            require(
                not (isinstance(value, str) and is_number(value)),
                f"{name} is read as text, write it like 0.0001: {value}",
            )

    def _check_augmentation(self) -> None:
        known = [*TECHNIQUES, "copy_paste"]
        require(
            isinstance(self.augmentation, list),
            "augmentation must be a list, for example [geometric]",
        )
        for name in self.augmentation:
            require(name in known, f"Unknown augmentation: {name}. Choose from {known}")
            settings = self.augmentations.get(name)
            require(isinstance(settings, dict), f"augmentations.{name} has no settings")
        try:
            build_transforms(self.to_dict())
            if "copy_paste" in self.augmentation:
                CopyPaste(**self.augmentations["copy_paste"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"Wrong augmentation settings: {error}") from error

    def to_dict(self) -> dict:
        return asdict(self)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def is_count(value, minimum: int = 1) -> bool:
    return type(value) is int and value >= minimum


def is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True
