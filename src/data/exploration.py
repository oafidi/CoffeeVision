from itertools import combinations
from pathlib import Path

import cv2
import imagehash
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.patches import Rectangle
from PIL import Image

from .prepare_raw import sha256


def fingerprints(root):
    return {p.relative_to(root): sha256(p) for p in root.rglob("*") if p.is_file()}


def measure(root, hashes):
    names = yaml.safe_load((root / "classes.yaml").read_text(encoding="utf-8"))["names"]
    mapping = pd.read_csv(root / "filename_mapping.csv")
    files = mapping.new_filename
    if not files.is_unique or not mapping.original_path.is_unique:
        raise ValueError("Duplicate names in filename_mapping.csv")
    if set(files) != {p.name for p in (root / "images").iterdir()}:
        raise ValueError("The mapping does not match images/")
    if {Path(f).stem + ".txt" for f in files} != {p.name for p in (root / "labels").iterdir()}:
        raise ValueError("The mapping does not match labels/")

    images, objects = [], []
    for filename in files:
        path = root / "images" / filename
        image_id = path.stem
        with Image.open(path) as im:
            width, height = im.size
            gray = np.array(im.convert("L"))
            phash = int(str(imagehash.phash(im, hash_size=8)), 16)
        label = root / "labels" / f"{image_id}.txt"
        count = 0
        for line_no, row in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not row.strip():
                continue
            try:
                cls, x, y, w, h = row.split()
                x, y, w, h = map(float, (x, y, w, h))
                if not np.isfinite([x, y, w, h]).all() or min(w, h) <= 0:
                    raise ValueError("Invalid dimensions or coordinates")
                name = names[int(cls)]
            except (ValueError, KeyError) as exc:
                raise ValueError(f"Cannot measure {label.name}, line {line_no}: {row}") from exc
            objects.append(
                {
                    "image_id": image_id,
                    "label": name,
                    "x": x,
                    "y": y,
                    "w": w,
                    "h": h,
                    "area": w * h,
                    "aspect": w * width / (h * height),
                }
            )
            count += 1
        images.append(
            {
                "image_id": image_id,
                "path": path,
                "width": width,
                "height": height,
                "aspect": width / height,
                "objects": count,
                "brightness": gray.mean(),
                "sharpness": cv2.Laplacian(gray, cv2.CV_64F).var(),
                "sha256": hashes[path.relative_to(root)],
                "phash": phash,
            }
        )

    if not objects:
        raise ValueError("No objects to analyse")
    return pd.DataFrame(images).set_index("image_id"), pd.DataFrame(objects), list(names.values())


def compare_images(images):
    hashes = images.phash.tolist()
    distance = np.zeros((len(images), len(images)), dtype=np.uint8)
    for i, j in combinations(range(len(images)), 2):
        distance[i, j] = distance[j, i] = (int(hashes[i]) ^ int(hashes[j])).bit_count()
    i, j = np.triu_indices(len(images), 1)
    ids, digests = images.index.to_numpy(), images.sha256.to_numpy()
    pairs = pd.DataFrame(
        {"left": ids[i], "right": ids[j], "bits": distance[i, j], "exact": digests[i] == digests[j]}
    )
    return distance, pairs.sort_values("bits", kind="stable")


def contact_sheet(images, samples, boxes=None, colors=None, columns=3):
    rows = (len(samples) + columns - 1) // columns
    fig, axes = plt.subplots(
        rows, columns, figsize=(5.4 * columns, 3.8 * rows), squeeze=False, layout="constrained"
    )
    for ax in axes.flat:
        ax.axis("off")
    for ax, (image_id, caption) in zip(axes.flat, samples):
        info = images.loc[image_id]
        with Image.open(info.path) as im:
            width, height = im.size
            im.thumbnail((1000, 800))
            ax.imshow(im.convert("RGB"), extent=(0, width, height, 0))
            ax.set(xlim=(0, width), ylim=(height, 0))
        ax.set_title(f"{image_id}  /  {caption}", fontsize=10)
        if boxes is None:
            continue
        captions = []
        for b in boxes[boxes.image_id == image_id].itertuples():
            left = (b.x - b.w / 2) * info.width
            top = (b.y - b.h / 2) * info.height
            color = colors[b.label]
            ax.add_patch(
                Rectangle(
                    (left, top),
                    b.w * info.width,
                    b.h * info.height,
                    fill=False,
                    edgecolor=color,
                    linewidth=1.8,
                )
            )
            tag_x = min(max(0, left / width), 1 - 0.016 * len(b.label))
            tag_y = top / height
            if tag_y < 0.055:
                tag_y += 0.055
            if any(abs(tag_x - x) < 0.14 and abs(tag_y - y) < 0.06 for x, y in captions):
                tag_y = min(0.99, top / height + b.h + 0.055)
            captions.append((tag_x, tag_y))
            ax.text(
                tag_x * width,
                tag_y * height,
                b.label,
                fontsize=8,
                color="white",
                va="bottom",
                bbox={"facecolor": color, "edgecolor": "none", "pad": 1},
            )
    return fig


def overlap_candidates(boxes):
    scores = {}
    for image_id, group in boxes.groupby("image_id"):
        for a, b in combinations(group.itertuples(), 2):
            dx = min(a.x + a.w / 2, b.x + b.w / 2) - max(a.x - a.w / 2, b.x - b.w / 2)
            dy = min(a.y + a.h / 2, b.y + b.h / 2) - max(a.y - a.h / 2, b.y - b.h / 2)
            if dx > 0 and dy > 0:
                score = dx * dy / min(a.area, b.area)
                scores[image_id] = max(scores.get(image_id, 0), score)
    return sorted(scores, key=scores.get, reverse=True)
