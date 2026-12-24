# Dataset

## Source

We use the [Coffee Cups Counting](https://universe.roboflow.com/sirfary/coffee-cups-counting-jwdpf/) dataset by sirfarY, published on Roboflow Universe under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) licence.

The versions published by the author are resized and augmented, so we made our own copy with the original images:

| | |
| --- | --- |
| Roboflow project | `omars-workspace-nimdt/coffee-cups-counting-jwdpf-qazei` |
| Version | 1, without resizing or augmentation |
| Format | YOLO Darknet |

## Content

The dataset contains 721 images from coffee shops, with 1,361 labelled drinks. Some images are wide camera views and others are close-ups.

| ID | Class | Objects | Images |
| ---: | --- | ---: | ---: |
| 0 | caffellatte | 95 | 85 |
| 1 | coffee | 418 | 354 |
| 2 | juice | 10 | 5 |
| 3 | tea | 186 | 148 |
| 4 | water | 652 | 534 |

An image can contain several drinks, and 77 images have no labels.

## Download

For the exact version used by the team, follow the [DVC guide](dvc.md).
The steps below rebuild the dataset from Roboflow in a separate checkout.

1. Create a `.env` file in the project root with your Roboflow API key. Never commit this file.

   ```text
   ROBOFLOW_API_KEY=your_key
   ```

2. Install the dependencies and download the data:

   ```bash
   make install
   make data
   ```

Without `make`, install `requirements.txt` in a Python environment and run `python -m src.data.prepare_raw`.

The script merges the original train, validation and test images, then gives each image and its label the same new name:

```text
data/raw/
├── images/         image_001.jpg, image_002.jpg, ...
├── labels/         image_001.txt, image_002.txt, ...
└── classes.yaml    class IDs and names
```

Each line of a label file describes one drink. All values except the class are between 0 and 1:

```text
class_id x_center y_center width height
```

To compare another export without changing the tracked snapshot, run
`python -m src.data.prepare_raw --output data/source/comparison` with a new output directory.
The Roboflow version is set by `VERSION` in `src/data/prepare_raw.py`.

## Main findings

The full analysis is in the [notebook](../notebooks/01_dataset_analysis.ipynb).

- **Few examples of some drinks:** juice appears in only 5 images, while water makes up 48% of the drinks.
- **Small objects:** 82% of the drinks cover less than 1% of the image.
- **Similar scenes:** the cameras are fixed, so the positions and the lighting change very little.
- **Drinks that appear together:** 90% of the images with coffee also contain water.

## Limitations

- **Risk when splitting the data:** many images look almost the same. Similar images must stay in the same split, or the test score will be too optimistic.
- **Unclear labels:** some drinks are too small or blurry to recognize. `image_190` and `image_247` show the same scene, but the same cup is labelled coffee in one and caffellatte in the other.
- **Images without labels:** we need to check the 77 images by hand, because a drink may have been missed.
