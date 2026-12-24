import argparse
import json
import subprocess
from pathlib import Path

from dvc.config import Config


def configure(path: Path) -> None:
    root = Path.cwd()
    local = Path(".dvc/config.local")
    if not (root / ".dvc/config").is_file():
        raise ValueError("Run this command from the CoffeeVision repository root.")
    if path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Keep the OAuth JSON outside the repository.")
    subprocess.run(["git", "check-ignore", "-q", str(local)], check=True)
    client = json.loads(path.read_text(encoding="utf-8-sig")).get("installed", {})
    client_id = client.get("client_id", "")
    secret = client.get("client_secret", "")
    if not client_id.endswith(".apps.googleusercontent.com") or not secret:
        raise ValueError("Expected a Google OAuth Desktop app JSON file.")
    config = Config(dvc_dir=str((root / ".dvc").resolve()))
    if not config["remote"].get("storage", {}).get("url", "").startswith("gdrive://"):
        raise ValueError("Configure the storage Google Drive remote first.")
    with config.edit("local") as settings:
        remote = settings["remote"].setdefault("storage", {})
        remote["gdrive_client_id"] = client_id
        remote["gdrive_client_secret"] = secret


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("desktop_json", type=Path)
    configure(parser.parse_args().desktop_json)
    print("Google Drive client configured for this clone.")
