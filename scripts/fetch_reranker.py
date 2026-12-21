import argparse
from pathlib import Path

from packages.core.settings import load_environment
from packages.documents.files import DocumentError
from packages.retrieval.search import LIGHT_RERANKER, LocalReranker, reranker_files, supported_rerankers


def main() -> None:
    parser = argparse.ArgumentParser(description="Provision a supported local CPU reranker.")
    parser.add_argument("model", nargs="?", default=LIGHT_RERANKER, help="FastEmbed model name (default: %(default)s)")
    parser.add_argument("--list", action="store_true", help="list supported names without downloading")
    arguments = parser.parse_args()
    try:
        models = supported_rerankers()
        from huggingface_hub import snapshot_download
    except (DocumentError, ImportError):
        raise SystemExit("Run `make install-reranker` first.") from None
    if arguments.list:
        print("\n".join(sorted(models)))
        return
    model = models.get(arguments.model)
    if model is None:
        parser.error("Unsupported model; run with --list to see supported names.")

    reranker = LocalReranker(load_environment())
    try:
        snapshot = snapshot_download(
            model["sources"]["hf"] or arguments.model, cache_dir=reranker.cache, token=False,
            max_workers=2, allow_patterns=reranker_files(model),
        )
    except Exception as error:
        raise SystemExit(f"Could not fetch the CPU reranker from Hugging Face ({type(error).__name__}). Check network access and retry.") from None
    print(f"Cached {arguments.model} at revision {Path(snapshot).name}.")


if __name__ == "__main__":
    main()