import os
import re
import secrets
import subprocess
import sys
from pathlib import Path


def prepare_env(root: Path) -> None:
    target = root / ".env"
    if target.is_file():
        print("Using existing .env; no values changed.")
        return

    template = (root / ".env.example").read_text(encoding="utf-8")
    marker = "\nPOSTGRES_PASSWORD=\n"
    if template.count(marker) != 1:
        raise ValueError("Invalid database password placeholder")
    content = template.replace(marker, f"\nPOSTGRES_PASSWORD={secrets.token_urlsafe(32)}\n")
    try:
        descriptor = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        if not target.is_file():
            raise
        print("Using existing .env; no values changed.")
        return
    with os.fdopen(descriptor, "w", encoding="utf-8") as env_file:
        env_file.write(content)
    print("Created .env with a local database password. Select the local model explicitly.")


def check_version(label, command, minimum=()) -> bool:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True)
    except FileNotFoundError:
        print(f"MISSING {label}")
        return False
    except (OSError, subprocess.SubprocessError):
        print(f"UNAVAILABLE {label}: version check failed")
        return False

    version = re.search(r"\d+\.\d+(?:\.\d+)?", result.stdout)
    if version is None:
        print(f"UNAVAILABLE {label}: no usable version reported")
        return False
    if tuple(map(int, version.group().split("."))) < minimum:
        print(f"OUTDATED {label}: need {'.'.join(map(str, minimum))} or newer")
        return False
    print(f"OK {label}: {version.group()}")
    return True


def main() -> int:
    try:
        prepare_env(Path(__file__).resolve().parents[2])
    except (OSError, ValueError):
        print("Cannot initialize .env; check the template and workspace permissions.", file=sys.stderr)
        return 1

    checks = [
        check_version("Python", (sys.executable, "--version"), (3, 10)),
        check_version("Python venv with pip", (sys.executable, "-m", "ensurepip", "--version")),
        check_version("GNU Make", ("make", "--version")),
        check_version("Docker Engine", ("docker", "info", "--format", "{{.ServerVersion}}"), (28,)),
        check_version("Docker Compose", ("docker", "compose", "version", "--short"), (2, 20)),
        check_version("Ollama", ("ollama", "--version")),
    ]
    node_ok = check_version(
        "native Linux Node.js",
        ("node", "-p", "process.platform === 'linux' ? process.version : ''"),
        (22, 12),
    )
    checks.append(node_ok and check_version("npm", ("npm", "--version")))
    if not all(checks):
        print("Prerequisites are incomplete. See the Phase 01 guide for required tooling.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())