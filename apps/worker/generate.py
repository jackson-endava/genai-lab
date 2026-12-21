import os
import sys
from pathlib import Path

from packages.training.contracts import AdapterGeneration, Recipe, TrainingError


def main() -> int:
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1")
    try:
        from packages.training.engine import complete_adapter, merge_adapter

        payload = sys.stdin.buffer.read(384 * 1024)
        if len(sys.argv) == 3:
            merge_adapter(Path(sys.argv[1]), Recipe.model_validate_json(payload), Path(sys.argv[2]))
            return 0
        request = AdapterGeneration.model_validate_json(payload)
        response = complete_adapter(Path(sys.argv[1]), request)
    except (ImportError, IndexError, OSError, RuntimeError, ValueError, TrainingError):
        return 1
    print(response.model_dump_json())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())