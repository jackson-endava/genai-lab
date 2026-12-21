import os
from collections.abc import Mapping
from pathlib import Path

from dotenv import dotenv_values


ROOT = Path(__file__).resolve().parents[2]


def load_environment() -> dict[str, str]:
    values = dotenv_values(ROOT / ".env", interpolate=False)
    return {key: value for key, value in values.items() if value is not None} | dict(os.environ)


def number(environment: Mapping[str, str], key: str, default: int, maximum: int = 65535) -> int:
    try:
        value = int(environment.get(key) or default)
    except ValueError:
        value = 0
    if not 1 <= value <= maximum:
        raise ValueError(f"{key} must be an integer from 1 through {maximum}.")
    return value