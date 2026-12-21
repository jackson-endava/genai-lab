from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urlsplit


Provider = Literal["local", "api"]
LOCAL_KEYS = ("LOCAL_MODEL_NAME", "LOCAL_MODEL_BASE_URL")
API_KEYS = ("MODEL_API_NAME", "MODEL_API_BASE_URL", "MODEL_API_KEY")
LOOPBACK = {"localhost", "127.0.0.1", "::1"}


class ConfigurationError(ValueError):
    pass


@dataclass(frozen=True)
class Selection:
    provider: Provider
    model: str
    base_url: str = field(repr=False)
    api_key: str = field(default="", repr=False)


def checked_url(value: str, key: str, *, local: bool) -> str:
    try:
        parts = urlsplit(value)
        port = parts.port
        valid = (
            parts.hostname
            and port != 0
            and parts.username is None
            and not parts.query
            and not parts.fragment
            and not any(character.isspace() or ord(character) < 32 for character in value)
            and "\\" not in value
        )
        if valid and local and parts.scheme == "http" and parts.hostname in LOOPBACK and parts.path in {"", "/"}:
            return value.rstrip("/")
        if valid and not local and (parts.scheme == "https" or (parts.scheme == "http" and parts.hostname in LOOPBACK)):
            return value.rstrip("/")
    except ValueError:
        pass
    expected = "a loopback HTTP address" if local else "an HTTPS base URL (or loopback HTTP)"
    raise ConfigurationError(f"{key} must be {expected}, without credentials, queries, or fragments.")


def select_provider(environment: Mapping[str, str]) -> Selection:
    mode = environment.get("MODEL_PROVIDER", "auto").strip() or "auto"
    if mode not in {"auto", "local", "api"}:
        raise ConfigurationError("MODEL_PROVIDER must be auto, local, or api.")

    values = {key: environment.get(key, "").strip() for key in (*LOCAL_KEYS, *API_KEYS)}
    missing_local = [key for key in LOCAL_KEYS if not values[key]]
    missing_api = [key for key in API_KEYS if not values[key]]
    if mode == "local" or (mode == "auto" and not missing_local):
        if missing_local:
            raise ConfigurationError(f"Local model configuration is missing: {', '.join(missing_local)}.")
        return Selection(
            "local", values[LOCAL_KEYS[0]], checked_url(values[LOCAL_KEYS[1]], LOCAL_KEYS[1], local=True)
        )
    if mode == "api" or not missing_api:
        if missing_api:
            raise ConfigurationError(f"Model API configuration is missing: {', '.join(missing_api)}.")
        return Selection(
            "api", values[API_KEYS[0]], checked_url(values[API_KEYS[1]], API_KEYS[1], local=False), values[API_KEYS[2]]
        )
    raise ConfigurationError(
        f"No model provider is configured. Local is missing: {', '.join(missing_local)}; "
        f"API is missing: {', '.join(missing_api)}."
    )