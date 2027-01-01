import json

import numpy as np
import pandas as pd

from src.training.models.base import HISTORY
from src.training.report import best_epoch, save_report

HISTORY_ROWS = pd.DataFrame(
    [[1, 3.0, 3.2, 0.1], [2, 2.0, 2.5, 0.4], [3, 1.5, 2.6, 0.3]], columns=HISTORY
)
MATRIX = np.eye(6, dtype=int)


def names(folder):
    return sorted(path.name for path in folder.iterdir())


def test_best_epoch_has_the_highest_map():
    assert best_epoch(HISTORY_ROWS) == 2


def test_report_has_the_scores_the_history_and_the_charts(tmp_path):
    save_report(tmp_path, {"mAP50": 0.5}, HISTORY_ROWS, MATRIX)
    assert json.loads((tmp_path / "scores.json").read_text()) == {"mAP50": 0.5}
    assert pd.read_csv(tmp_path / "history.csv").equals(HISTORY_ROWS)
    charts = ["confusion_matrix.png", "loss.png", "map.png"]
    assert names(tmp_path) == sorted([*charts, "history.csv", "scores.json"])


def test_model_without_epochs_has_no_curves(tmp_path):
    save_report(tmp_path, {}, pd.DataFrame(columns=HISTORY), MATRIX)
    assert names(tmp_path) == ["confusion_matrix.png", "scores.json"]


def test_model_that_finds_nothing_still_has_charts(tmp_path):
    history = HISTORY_ROWS.assign(**{"mAP50-95": 0.0})
    save_report(tmp_path, {}, history, np.zeros((6, 6), dtype=int))
    assert (tmp_path / "map.png").exists()
