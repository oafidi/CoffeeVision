"""Save the scores and the charts of a run, the same way for every model."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from .augment import CLASS_NAMES

BLUE, ORANGE, INK, GREY = "#257de0", "#f47230", "#191919", "#666666"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", BLUE])


def save_report(
    output: Path, scores: dict, history: pd.DataFrame, matrix: np.ndarray
) -> None:
    """Write scores.json, history.csv and the charts in this folder.

    A model that is not trained in epochs has an empty history, so no curves.
    """
    (output / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
    draw_confusion(matrix).savefig(output / "confusion_matrix.png")
    if not history.empty:
        history.to_csv(output / "history.csv", index=False)
        draw_map(history).savefig(output / "map.png")
        draw_loss(history).savefig(output / "loss.png")


def best_epoch(history: pd.DataFrame) -> int:
    return int(history["epoch"].iloc[history["mAP50-95"].argmax()])


def draw_map(history: pd.DataFrame) -> Figure:
    figure, axes = new_chart("mAP50-95 on the validation images")
    axes.plot(history["epoch"], history["mAP50-95"], color=BLUE, linewidth=2)
    epoch = best_epoch(history)
    score = history["mAP50-95"].max()
    axes.plot(epoch, score, "o", color=BLUE, markersize=8, markeredgecolor="white")
    axes.annotate(
        f"best: {score:.3f} (epoch {epoch})",
        (epoch, score),
        xytext=(0, 9),
        textcoords="offset points",
        # Keep the text inside the chart when the best epoch is near a side.
        ha="left" if epoch < history["epoch"].mean() else "right",
        color=INK,
    )
    axes.set_ylim(0, max(score * 1.2, 0.01))
    return figure


def draw_loss(history: pd.DataFrame) -> Figure:
    figure, axes = new_chart("Loss on the train and validation images")
    for name, color in (("train", BLUE), ("validation", ORANGE)):
        values = history[f"{name}_loss"]
        axes.plot(history["epoch"], values, color=color, linewidth=2, label=name)
    axes.set_ylim(bottom=0)
    axes.legend(frameon=False, labelcolor=INK)
    return figure


def new_chart(title: str) -> tuple[Figure, Axes]:
    """Return an empty chart with the epochs on the horizontal axis."""
    figure = Figure(figsize=(7, 4), dpi=120, layout="constrained")
    axes = figure.subplots()
    axes.set_title(title, loc="left", color=INK)
    axes.set_xlabel("epoch", color=GREY)
    axes.xaxis.get_major_locator().set_params(integer=True)
    axes.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    axes.tick_params(colors=GREY, length=0)
    axes.spines[["top", "right", "left"]].set_visible(False)
    return figure, axes


def draw_confusion(matrix: np.ndarray) -> Figure:
    """Draw the number of drinks. The colour is the share of the real class."""
    figure = Figure(figsize=(6.5, 5.5), dpi=120, layout="constrained")
    axes = figure.subplots()
    share = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    axes.imshow(share, cmap=BLUES, vmin=0, vmax=1)
    for (row, column), count in np.ndenumerate(matrix):
        if count:
            color = "white" if share[row, column] > 0.8 else INK
            axes.text(column, row, count, ha="center", va="center", color=color)

    places = range(len(CLASS_NAMES) + 1)
    axes.set_xticks(places, [*CLASS_NAMES, "missed"], rotation=30, ha="right")
    axes.set_yticks(places, [*CLASS_NAMES, "no drink"])
    axes.set_xlabel("found by the model", color=GREY)
    axes.set_ylabel("real drink", color=GREY)
    axes.set_title("Confusion matrix on the validation images", loc="left", color=INK)
    axes.tick_params(colors=INK, length=0)
    axes.spines[:].set_visible(False)
    return figure
