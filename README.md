# CoffeeVision

CoffeeVision is a computer vision project designed to detect, classify,
and count beverages such as coffee, juice, tea, and water in coffee shop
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

- [DVC guide](docs/dvc.md): install the project and download the dataset
- [Dataset guide](docs/dataset.md): content, main findings and limitations
- [Training guide](docs/training.md): start an experiment and read its results
- [Notebook](notebooks/01_dataset_analysis.ipynb): full analysis of the dataset
