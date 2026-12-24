# CoffeeVision

CoffeeVision is a computer vision project designed to detect, classify,
and count beverages such as coffee, jus, tea, and water in coffee shop
environments.

The project combines object detection, computer vision research, and
MLOps practices to build a reliable, reproducible, and deployable
real-time detection system.

## Objectives

- Detect and classify beverages in images and video streams.
- Explore and compare object detection architectures.
- Improve model performance through scientific experimentation.
- Implement automated training, evaluation, deployment, and monitoring
  pipelines.

## Dataset

The project uses the [Coffee Cups Counting dataset](https://universe.roboflow.com/sirfary/coffee-cups-counting-jwdpf/)
available on Roboflow Universe as an initial data source.

The dataset may be extended with additional annotated images to improve
class coverage, diversity, and robustness under real-world conditions.

Follow the [DVC guide](docs/dvc.md) to pull the versioned dataset from Google Drive.
See the [dataset guide](docs/dataset.md) for the unprocessed export,
local setup and findings. Run the [exploration notebook](notebooks/01_dataset_analysis.ipynb)
to reproduce the analysis.
