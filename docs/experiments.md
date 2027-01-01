# Experiments

We compare three families of object detectors on the CoffeeVision dataset. We want to answer three questions:

1. Which model detects the drinks best?
2. Do larger images help to find small drinks?
3. Does data augmentation improve the results?

## Models

| Family | Model | Why we test it |
| --- | --- | --- |
| Classical | HOG + linear SVM | Baseline that shows how much deep learning adds |
| CNN | YOLOv9c | CNN detector without attention blocks |
| Transformer | RF-DETR Small | Transformer detector, similar in size to YOLOv9c |

YOLOv9c and RF-DETR Small start from pretrained weights. HOG + SVM is trained from zero.

## Image sizes

We test **640** and **960** pixels, because 82% of the drinks cover less than 1% of the image. Images keep their proportions, and borders fill the empty space.

## Data augmentation

Each choice answers a problem found in the [dataset analysis](../notebooks/01_dataset_analysis.ipynb).

| Augmentation | What it does | Problem it answers |
| --- | --- | --- |
| None | Keeps the original images | Reference |
| Geometric | Horizontal flip, small move, zoom and small rotation | Drinks are often in the same places |
| Photometric | Brightness, contrast, a very small colour change and a light blur | Almost all images have the same lighting |
| Copy-paste | Adds juice and caffellatte cut from other training images | These two classes are rare |

Augmentation is applied to the training images only. The default augmentations of each library are turned off.

HOG + SVM is not tested with copy-paste, because it learns from small crops and not from full scenes.

## Runs

### Step 1: choose the image size

| Run | Model | Augmentation | Image size |
| --- | --- | --- | --- |
| 1 | YOLOv9c | None | 640 |
| 2 | YOLOv9c | None | 960 |
| 3 | RF-DETR Small | None | 640 |
| 4 | RF-DETR Small | None | 960 |
| 5 | HOG + SVM | None | 640 |
| 6 | HOG + SVM | None | 960 |

The best size is chosen separately for each model.

### Step 2: test the augmentations

| Run | Model | Augmentation | Image size |
| --- | --- | --- | --- |
| 7 | YOLOv9c | Geometric + photometric | Best of runs 1 and 2 |
| 8 | YOLOv9c | Geometric + photometric + copy-paste | Best of runs 1 and 2 |
| 9 | RF-DETR Small | Geometric + photometric | Best of runs 3 and 4 |
| 10 | RF-DETR Small | Geometric + photometric + copy-paste | Best of runs 3 and 4 |
| 11 | HOG + SVM | Geometric + photometric | Best of runs 5 and 6 |

### Step 3: final test

We keep the best configuration of each model, change nothing more, and evaluate the three **once** on the test set.

## Training settings

| Setting | YOLOv9c and RF-DETR Small |
| --- | --- |
| Maximum epochs | 100 |
| Early stopping | After 20 epochs without improvement |
| Batch size | Same for both models |
| Optimizer and learning rate | Recommended settings of each model |
| Hardware | Kaggle T4 GPU |

All runs, including HOG + SVM, use seed 42.

## Rules for a fair comparison

- All runs use the same `splits.csv`. Similar images always stay in the same split.
- All models are scored by the same code.
- All choices are made on the validation set, never on the test set.
- When two results are very close, we keep the simpler configuration.

## Metrics

- **Main metric:** mAP50-95
- **Other scores:** mAP50, AP for each class and AP on small drinks
- **Cost:** time per image, number of parameters and training time

## Limits

- Each configuration is trained once, so a small difference can be due to luck.
- The validation set has only 2 juices, so `AP_juice` is not reliable.
- The image size is chosen without augmentation.
- The two deep learning models do not have the same pretraining.
- Most images come from two fixed cameras, so the results may not apply to other coffee shops.