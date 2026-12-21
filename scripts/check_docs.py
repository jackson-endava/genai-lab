import re
from pathlib import Path
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
INLINE_LINK = re.compile(r"\[[^\]\n]+\]\(([^)\s]+)\)")
REQUIRED_DOCS = (
    "README.md",
    "LOCAL_AGENTIC_AI_LAB.md",
    "PHASES.md",
    "IMPLEMENTATION_STATUS.md",
    "WORKFLOWS.md",
    "docs/architecture.md",
    "docs/documentation-map.md",
)


def local_links(source: Path) -> set[Path]:
    destinations = set()
    for link in INLINE_LINK.findall(source.read_text(encoding="utf-8")):
        target = urlsplit(link)
        if not target.scheme and not target.netloc and target.path:
            destinations.add((source.parent / unquote(target.path)).resolve())
    return destinations


def main() -> int:
    phases = sorted(ROOT.glob("phases/[0-9][0-9]-*/README.md"))
    workflows = set(ROOT.glob("docs/workflows/*.md"))
    required = {ROOT / name for name in REQUIRED_DOCS}
    missing = {path for path in required if not path.is_file()}
    if missing:
        for path in sorted(missing):
            print(f"Missing required document: {path.relative_to(ROOT)}")
        return 1

    docs = required | set(phases) | set(ROOT.glob("docs/**/*.md"))
    links = {path: local_links(path) for path in docs}
    errors = []

    for source, destinations in sorted(links.items()):
        for destination in sorted(destinations):
            if not destination.is_relative_to(ROOT) or not destination.exists():
                errors.append(f"{source.relative_to(ROOT)}: invalid local link {destination}")

    if [phase.parent.name.split("-", 1)[0] for phase in phases] != [
        f"{number:02d}" for number in range(1, 11)
    ]:
        errors.append("Expected exactly one numbered README for each phase from 01 to 10.")

    for index, expected in (
        ("PHASES.md", set(phases)),
        ("WORKFLOWS.md", workflows),
        ("docs/documentation-map.md", workflows),
    ):
        for path in sorted(expected - links[ROOT / index]):
            errors.append(f"{index}: missing link to {path.relative_to(ROOT)}")

    for phase in phases:
        if not links[phase] & workflows:
            errors.append(f"{phase.relative_to(ROOT)}: no workflow linked")
    for workflow in sorted(workflows):
        owners = links[workflow] & set(phases)
        if not owners or any(workflow not in links[phase] for phase in owners):
            errors.append(f"{workflow.relative_to(ROOT)}: missing reciprocal phase ownership")

    if errors:
        print("\n".join(errors))
        return 1
    print(f"Checked {len(docs)} Markdown files: {len(phases)} phases and {len(workflows)} workflows.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())