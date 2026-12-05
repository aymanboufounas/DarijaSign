from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def load_config(path=None):
    with Path(path or ROOT / "config.yaml").open(encoding="utf-8") as file:
        return yaml.safe_load(file)
