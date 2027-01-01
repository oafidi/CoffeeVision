import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Load kaggle/run.py, with its folders in tmp_path."""
    spec = importlib.util.spec_from_file_location("kaggle_run", "kaggle/run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("CODE", "INPUT", "OUTPUT", "TRAINING"):
        folder = tmp_path / name.lower()
        folder.mkdir()
        monkeypatch.setattr(module, name, folder)
    return module


@pytest.fixture
def commands(run, monkeypatch):
    """Remember the commands instead of running them."""
    calls = []
    monkeypatch.setattr(
        run.subprocess, "run", lambda command, **options: calls.append(command)
    )
    return calls


def test_images_are_found_in_a_subfolder(run):
    clean = run.INPUT / "coffeevision-clean/clean"
    for name in ("images", "labels"):
        (clean / name).mkdir(parents=True)
    (clean / "labels/image_001.txt").touch()
    assert run.find_images(run.INPUT) == clean


def test_dataset_without_labels_stops(run):
    (run.INPUT / "images").mkdir()
    with pytest.raises(FileNotFoundError, match="no images and labels"):
        run.find_images(run.INPUT)


def fake_torch(monkeypatch, gpu):
    cuda = SimpleNamespace(is_available=lambda: gpu)
    torch = SimpleNamespace(__version__="2.9.0+cu126", cuda=cuda)
    monkeypatch.setitem(sys.modules, "torch", torch)
    vision = SimpleNamespace(__version__="0.24.0+cu126")
    monkeypatch.setitem(sys.modules, "torchvision", vision)


def test_pytorch_of_kaggle_is_kept(run, commands, monkeypatch):
    fake_torch(monkeypatch, gpu=True)
    requirements = Path("requirements.txt").read_text()
    (run.CODE / "requirements.txt").write_text(requirements)
    run.install_packages()

    command = commands[0]
    packages = {part.split("==")[0] for part in command if "==" in part}
    assert packages == run.PACKAGES  # all of them are still in requirements.txt
    keep = Path(command[command.index("-c") + 1]).read_text()
    assert keep == "torch==2.9.0+cu126\ntorchvision==0.24.0+cu126\n"


def test_no_gpu_stops_before_the_training(run, commands, monkeypatch):
    fake_torch(monkeypatch, gpu=False)
    with pytest.raises(RuntimeError, match="No GPU"):
        run.install_packages()
    assert not commands


def test_training_uses_the_options_of_train_py(run, commands, monkeypatch):
    from src.training import train

    run.train(run.INPUT)
    assert commands[0][1:3] == ["-m", "src.training.train"]
    received = {}
    monkeypatch.setattr(train, "train", lambda *args: received.update(args=args))
    monkeypatch.setattr(sys, "argv", commands[0][2:])
    train.main()
    _, clean, _, output = received["args"]
    assert (clean, output) == (run.INPUT, run.TRAINING)


def test_report_shows_only_the_charts_that_exist(run):
    (run.TRAINING / "model").mkdir()
    (run.TRAINING / "model/best.pt").touch()
    (run.TRAINING / "dataset").mkdir()
    scores = {"mAP50-95": 0.51239, "best_epoch": 24}
    (run.TRAINING / "scores.json").write_text(json.dumps(scores))
    (run.TRAINING / "confusion_matrix.png").touch()
    run.write_results("yolov9c-adamw")

    report = (run.OUTPUT / "report.md").read_text()
    assert "## Results of `yolov9c-adamw`" in report
    assert "| mAP50-95 | 0.512 |\n| best_epoch | 24 |" in report
    assert "![Confusion matrix](confusion_matrix.png)" in report
    assert "map.png" not in report
    assert (run.OUTPUT / "model/best.pt").exists()
    assert not (run.OUTPUT / "dataset").exists()  # these images show faces
