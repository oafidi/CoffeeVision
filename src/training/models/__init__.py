"""Link each model name of config.yaml to its class."""

from ..config import Config
from .base import Detector
from .yolov9c import YOLOv9c

MODELS: dict[str, type[Detector]] = {"yolov9c": YOLOv9c}


def create_model(config: Config) -> Detector:
    """Create the model chosen in the config, with its settings."""
    if config.model not in MODELS:
        raise ValueError(f"{config.model} has no class in src/training/models yet")
    return MODELS[config.model](**config.models[config.model])
