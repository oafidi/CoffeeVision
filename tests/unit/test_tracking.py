import mlflow
import pytest

from src.training import tracking

CONFIG = {"model": "yolov9c", "seed": 42, "training": {"epochs": 100}}


@pytest.fixture
def data(tmp_path):
    (tmp_path / "metadata").mkdir()
    (tmp_path / "metadata/splits.csv").write_text("image_id,group,split\n")
    (tmp_path / "clean.dvc").write_text("outs:\n- md5: abc.dir\n  path: clean\n")
    return tmp_path


def test_flatten_joins_the_names():
    assert tracking.flatten(CONFIG) == {
        "model": "yolov9c",
        "seed": 42,
        "training.epochs": 100,
    }


def test_data_version_changes_with_the_split(data):
    before = tracking.data_version(data)
    (data / "metadata/splits.csv").write_text(
        "image_id,group,split\nimage_001,0,train\n"
    )
    after = tracking.data_version(data)

    assert before["data.clean"] == after["data.clean"] == "abc.dir"
    assert before["data.splits"] != after["data.splits"]


@pytest.fixture
def local_mlflow(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    yield
    mlflow.set_tracking_uri(previous)


def test_save_run_keeps_everything(data, local_mlflow):
    tags = {"commit": "abc123", "member": "omar", "kernel": "omar/train/3"}

    run = mlflow.get_run(tracking.save_run("test", CONFIG, {"mAP50": 0.5}, tags, data))

    assert run.info.run_name == "test"
    assert run.data.metrics == {"mAP50": 0.5}
    assert run.data.params["training.epochs"] == "100"
    assert run.data.params["data.clean"] == "abc.dir"
    assert tags.items() <= run.data.tags.items()


def test_a_kaggle_run_is_found_after_it_is_saved(data, local_mlflow):
    assert not tracking.is_saved("omar/train/3")
    tracking.save_run("test", CONFIG, {"mAP50": 0.5}, {"kernel": "omar/train/3"}, data)
    assert tracking.is_saved("omar/train/3")
    assert not tracking.is_saved("omar/train/4")
