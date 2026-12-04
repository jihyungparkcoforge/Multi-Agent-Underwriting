"""Resolve provider model names from the environment or the project configuration."""

import os
import tomllib
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parents[3] / "config.toml"


def model_name(setting: str) -> str:
    if override := os.environ.get(setting, "").strip():
        return override

    with CONFIG_PATH.open("rb") as config:
        value = tomllib.load(config).get("models", {}).get(setting)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Set {setting} in the environment or in [models] in config.toml")
    return value.strip()


def timeout_seconds(provider: str) -> float:
    with CONFIG_PATH.open("rb") as config:
        value = tomllib.load(config)["timeout_seconds"][provider]
    if type(value) not in (float, int) or not 0 < value < float("inf"):
        raise ValueError(f"Expected a positive finite timeout for {provider}")
    return float(value)
