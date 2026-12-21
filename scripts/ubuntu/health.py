import http.client
import json
import subprocess
import sys
from urllib.parse import urlsplit


SERVICES = ("postgres", "qdrant", "redis")
MODEL_KEYS = {"LOCAL_MODEL_NAME", "LOCAL_MODEL_BASE_URL"}


def compose_output(compose, *args) -> str:
    result = subprocess.run([*compose, *args], capture_output=True, text=True, timeout=20, check=True)
    return result.stdout.strip()


def model_settings(environment: str) -> dict[str, str]:
    settings = {}
    for line in environment.splitlines():
        key, separator, value = line.partition("=")
        if separator and key in MODEL_KEYS:
            settings[key] = value
    return settings


def check_services(compose) -> bool:
    try:
        output = compose_output(compose, "ps", "--all", "--format", "json")
        rows = json.loads(output) if output.startswith("[") else [
            json.loads(line) for line in output.splitlines()
        ]
        states = {row["Service"]: row for row in rows}
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
        print("NOT READY core services: cannot read Compose status; check Docker and .env.")
        return False

    healthy = True
    for service in SERVICES:
        state = states.get(service, {})
        if state.get("State") == "running" and state.get("Health") == "healthy":
            print(f"OK {service}: healthy")
        else:
            print(f"NOT READY {service}: {state.get('Health') or state.get('State') or 'not started'}")
            healthy = False
    return healthy


def check_model(settings: dict[str, str]) -> bool:
    name = settings.get("LOCAL_MODEL_NAME", "").strip()
    base_url = settings.get("LOCAL_MODEL_BASE_URL", "").strip()
    if not name or not base_url:
        print("NOT READY Ollama: set LOCAL_MODEL_NAME and LOCAL_MODEL_BASE_URL in .env.")
        return False

    try:
        endpoint = urlsplit(base_url)
        valid = (
            endpoint.scheme == "http"
            and endpoint.hostname in {"localhost", "127.0.0.1", "::1"}
            and endpoint.username is None
            and endpoint.path in {"", "/"}
            and not endpoint.query
            and not endpoint.fragment
        )
        if not valid:
            raise ValueError("Not a loopback Ollama endpoint")
        connection = http.client.HTTPConnection(endpoint.hostname, endpoint.port, timeout=5)
    except ValueError:
        print("NOT READY Ollama: LOCAL_MODEL_BASE_URL must be a loopback HTTP URL without credentials.")
        return False

    try:
        connection.request("GET", "/api/tags")
        with connection.getresponse() as response:
            if response.status != 200:
                print(f"NOT READY Ollama: model discovery returned HTTP {response.status}.")
                return False
            document = json.loads(response.read(1024 * 1024))
            models = document["models"]
            if not isinstance(models, list):
                raise ValueError("Invalid model inventory")
    except (OSError, ValueError, TypeError, KeyError, http.client.HTTPException):
        print("NOT READY Ollama: cannot read model inventory from the configured endpoint.")
        return False
    finally:
        connection.close()

    if not any(isinstance(model, dict) and model.get("name") == name for model in models):
        print("NOT READY Ollama: configured model tag is not installed; check `ollama list`.")
        return False
    print("OK Ollama: configured model tag is available")
    return True


def main(compose) -> int:
    services_ready = check_services(compose)
    try:
        settings = model_settings(compose_output(compose, "config", "--environment"))
    except (OSError, subprocess.SubprocessError):
        print("NOT READY Ollama: cannot read local Compose configuration; check .env.")
        return 1
    model_ready = check_model(settings)
    return int(not (services_ready and model_ready))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))