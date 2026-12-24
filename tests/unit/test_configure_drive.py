import json
import subprocess

import pytest
from dvc.config import Config

from src.data.configure_drive import configure


@pytest.fixture
def client(tmp_path, monkeypatch):
    root = tmp_path / "clone"
    root.mkdir()
    monkeypatch.chdir(root)
    subprocess.run(["git", "init", "-q"], check=True)
    dvc = root / ".dvc"
    dvc.mkdir()
    (dvc / ".gitignore").write_text("/config.local\n")
    (dvc / "config").write_text("['remote \"storage\"']\n    url = gdrive://example\n")
    path = tmp_path / "desktop.json"
    credentials = {"client_id": "test.apps.googleusercontent.com", "client_secret": "sample"}
    path.write_text(json.dumps({"installed": credentials}))
    return dvc, path


def test_credentials_stay_local(client):
    dvc, path = client
    shared = (dvc / "config").read_bytes()
    configure(path)
    configure(path)
    assert (dvc / "config").read_bytes() == shared
    remote = Config(dvc_dir=str(dvc))["remote"]["storage"]
    assert remote["url"] == "gdrive://example"
    assert remote["gdrive_client_secret"] == "sample"
    assert remote["gdrive_client_id"] == "test.apps.googleusercontent.com"
    subprocess.run(["git", "check-ignore", "-q", ".dvc/config.local"], check=True)


def test_reject_wrong_client_type(client):
    dvc, path = client
    path.write_text('{"web": {}}')
    with pytest.raises(ValueError, match="Desktop"):
        configure(path)
    assert not (dvc / "config.local").exists()


def test_reject_json_in_repository(client):
    dvc, path = client
    with pytest.raises(ValueError, match="outside"):
        configure(dvc.parent / path.name)


def test_refuse_unprotected_config(client):
    dvc, path = client
    (dvc / ".gitignore").write_text("")
    with pytest.raises(subprocess.CalledProcessError):
        configure(path)
    assert not (dvc / "config.local").exists()
