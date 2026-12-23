# CoffeeVision dataset

## Source and version

The dataset comes from [sirfarY’s coffee cups counting project](https://universe.roboflow.com/sirfary/coffee-cups-counting-jwdpf/) on Roboflow Universe, published in April 2025 under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It includes wide café surveillance views and close-ups of drinks. Credit the author, link to the source and licence, and indicate any changes when reusing it.

We exported **CoffeeVision raw 721**, version 1 of the project copy `coffee-cups-counting-jwdpf-fzl3a`, on 23 December 2026 in **YOLO Darknet** format. This copy retained the original 632 training, 77 validation and 12 test frames. Roboflow recorded no preprocessing or augmentation. The importer combines all three partitions without creating a new split. It renames files and preserves the bytes supplied by the export. The JPEGs are Roboflow exports. We cannot verify byte identity with the camera files before upload.

The original publisher’s [v1](https://universe.roboflow.com/sirfary/coffee-cups-counting-jwdpf/dataset/1) and [v2](https://universe.roboflow.com/sirfary/coffee-cups-counting-jwdpf/dataset/2) each contain 1,985 images stretched to 640 × 640. Version 2 also applies contrast adjustment and three outputs per training image. These transformations would bias the measurements of shape, illumination, focus and similarity.

### Why Darknet

The native YOLOv8 export includes 31 polygon annotations in 30 files. The Darknet export of the same snapshot supplies five fields for all 1,361 objects. We compared both exports. All 721 JPEGs and 1,330 existing box rows matched byte for byte. For the 31 polygons, the exported rectangles matched their axis-aligned extents within 0.000001 in normalized coordinates. The class IDs agreed. No local conversion or label correction was necessary.

### Obtain the files

1. Sign in and open the [721 source images](https://universe.roboflow.com/sirfary/coffee-cups-counting-jwdpf/browse). If you have access to the team snapshot, use **CoffeeVision raw 721**. Otherwise use **Fork Dataset** to copy the original project to your workspace.
2. In **Versions**, keep the original partitions. Check that both **Preprocessing** and **Augmentation** are empty. Confirm the output count of 721 before creating the version. Check your workspace quota first.
3. Select **Download Dataset → YOLO Darknet → Download zip to computer**. Keep the ZIP outside Git. Each partition contains JPEG and TXT pairs plus `_darknet.labels`. The lines in that file define the numeric ID order. All three dictionaries must agree.

The archive used for this analysis has SHA-256 `78656c336d97cf5280c90658c7125307a7aa4ba416bd837e001c006171b2ffed`. Regenerating an export may change the ZIP metadata. Check the source snapshot and contents as well.

## Reproduce the import

Run from the repository root in PowerShell. The tested interpreter was Python 3.13. Skip the first command if the environment already exists. Adjust the ZIP path if needed.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-eda.txt
python -m pytest -q tests/unit/test_prepare_raw.py
python -m src.data.prepare_raw --input "$HOME\Downloads\coffee cups counting.v1-coffeevision-raw-721.darknet.zip"
```

Within each source partition the importer sorts paths, pairs files by stem and assigns a unique ID. Train comes first, followed by validation and test. The same stem can occur in two partitions. Missing or ambiguous pairs, orphan labels, conflicting class lists and non-empty rows with a field count other than five stop the import. Empty files are preserved. The importer verifies SHA-256 for every copy and refuses to overwrite an existing destination. For a separate comparison, use `--output data/source/comparison`.

```text
data/raw/
├── images/                image_001.jpg … image_721.jpg
├── labels/                image_001.txt … image_721.txt
├── classes.yaml           original IDs and names
└── filename_mapping.csv   original_path,new_filename
```

Each annotation consists of `class_id x_center y_center width height`. Coordinates and dimensions are fractions of frame width and height. The CSV stores paths relative to the ZIP root. For example, `image_001.jpg` comes from `train/Capture-d-ecran-2025-03-08-210321_png.rf.6fbfc2e388a2dbedf0ebb84267c98fc0.jpg`.

## Reproduce the exploration

Open [01_dataset_analysis.ipynb](../notebooks/01_dataset_analysis.ipynb) with the project kernel and run all cells. For a local copy including the camera frames, use these commands instead.

```powershell
python -m jupyter nbconvert --execute --to notebook notebooks/01_dataset_analysis.ipynb --output-dir artifacts/eda --ExecutePreprocessor.timeout=900
python -m jupyter nbconvert --to html --no-input artifacts/eda/01_dataset_analysis.ipynb
```

The notebook checks every raw file against its initial SHA-256 digest after plotting. Keep outputs containing camera frames under `artifacts/eda/`. The source directory, raw data, ZIPs and local report are ignored by Git. Check `git status --short` before committing.

## Results from the 721 source frames

The export contains 1,361 objects across 644 frames with annotations. A frame can contain several classes, so image counts do not add up to 721. The last column counts frames in which only that class is labelled.

| ID | Class | Objects | Images | Images with no other class |
| ---: | --- | ---: | ---: | ---: |
| 0 | caffellatte | 95 | 85 | 10 |
| 1 | coffee | 418 | 354 | 30 |
| 2 | juice | 10 | 5 | 3 |
| 3 | tea | 186 | 148 | 61 |
| 4 | water | 652 | 534 | 139 |

**Sampling.** Water represents 47.9% of instances. The five juice frames each contain two similar orange drinks, with several views of the same counter. Collect independent juice scenes and track recall for each class. The median is two objects per frame. The maximum is nine, with 39 frames containing five or more. Keep these crowded scenes in a separate evaluation slice.

**Resolution and scale.** There are 229 distinct image dimensions. The most frequent is 2688 × 1664 (457 frames), followed by 2000 × 1664 (29). Frame aspect ratios range from 0.794 to 5.053. With YOLO coordinates, relative area is width times height. Of the boxes, 1,120 (82.3%) occupy less than 1% of the frame, 193 occupy 1–10% and 48 occupy more than 10%. These are exploratory thresholds. Coffee has the smallest median footprint (0.177%). Compare 640 and 960 pixel inputs with aspect-preserving padding and test tiling if small-object recall remains low.

**Geometry and context.** The median width-to-height ratio in pixels ranges from 0.47 for water to 0.93 for caffellatte. A single cell near (0.55, 0.75) holds 9.3% of all centres on a 10 × 10 grid. Water appears in 320 of 354 coffee frames (90.4%). Check performance when coffee appears alone or away from the counter, where these cues are less reliable.

**Lighting and focus.** The central 90% of mean grayscale intensities spans 89.60–119.26 on a 0–255 scale. Only two images average below 50. The median Laplacian variance is 925.60. The 73 frames scoring at or below 309.46 warrant inspection. This lower decile does not measure the true blur rate. Texture, native resolution and camera overlays also affect the score.

**Leakage risk.** No two files have the same SHA-256 digest. Of 259,560 distinct pairs, 5,275 pairs involving 540 images have a 64-bit pHash distance of six or less. The count drops to 1,870 at four bits. The fixed viewpoints make unrelated scenes look similar. Group confirmed sequences using timestamps and scene review before any future split.

## Cases for the annotation team

- **Empty labels.** All 77 empty files have matching images. In `image_019` a hand appears to hold a cup. Its contents are unclear. Check annotation policy before treating all empty labels as true negatives.
- **Conflicting classes.** `image_190` and `image_247` share a timestamp and nearly identical framing. A cup near the same location is labelled coffee in one and caffellatte in the other. Resolve the class before training.
- **Partial occlusion.** In `image_009` a cup hides part of a bottle. Establish whether boxes should include hidden portions. Across the dataset 148 frames have intersecting boxes, which alone cannot confirm occlusion.
- **Box edges.** The normalized top edge is below −0.000001 in `image_030`, `image_042`, `image_113`, `image_172` and `image_711`. The largest excursion is approximately 0.000053. Review precision and clipping policy during validation.

All 721 images and 721 label files matched the downloaded Darknet archive byte for byte. The 1,444 files in `data/raw/`, including the class map and filename mapping, retained their original hashes throughout the analysis. No source image or annotation was removed or corrected.
