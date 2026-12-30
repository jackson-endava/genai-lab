import re
from html import escape
from pathlib import Path, PurePosixPath
from posixpath import normpath
from urllib.parse import quote, unquote, urlsplit, urlunsplit

from fastapi import APIRouter
from fastapi.responses import HTMLResponse, PlainTextResponse
from markdown_it import MarkdownIt

from apps.api.http import problem
from packages.core.settings import ROOT


PREFIX = "/api/guides"
ROOT_FILES = {"README.md", "PHASES.md", "WORKFLOWS.md", "IMPLEMENTATION_STATUS.md", "LOCAL_AGENTIC_AI_LAB.md",
              ".env.example", "Makefile", "package.json"}
DOCS = tuple(map(PurePosixPath, ("docs", "phases", "examples")))
SOURCE = tuple(map(PurePosixPath, ("apps/api", "apps/web/src", "apps/worker", "infra", "packages", "scripts")))
FIXTURES = {PurePosixPath("training/datasets", name) for name in ("aws-format-v1.json", "aws-topics-v1.json", "pii-detection-v1.json")}
SOURCE_SUFFIXES = {".py", ".ts", ".tsx", ".sql", ".yaml"}
LINK_ATTRS = 'target="_blank" rel="noopener noreferrer"'
HEADERS = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
           "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; frame-ancestors 'none'"}
MARKDOWN = MarkdownIt("commonmark", {"html": False}).enable("table")

router = APIRouter(prefix=PREFIX, include_in_schema=False)


def published_path(name: str) -> Path | None:
    relative = PurePosixPath(name)
    if relative.is_absolute() or not relative.parts or (name not in ROOT_FILES and any(part.startswith(".") for part in relative.parts)):
        return None
    path = ROOT.joinpath(*relative.parts)
    try:
        if path.resolve() != path:
            return None
    except (OSError, RuntimeError, ValueError):
        return None
    if path.is_dir():
        browsable = any(relative.is_relative_to(base) or base.is_relative_to(relative) for base in DOCS + SOURCE)
        fixture_parent = any(fixture.is_relative_to(relative) for fixture in FIXTURES)
        return path if browsable or fixture_parent else None
    if not path.is_file():
        return None
    if name in ROOT_FILES or relative in FIXTURES:
        return path
    if path.suffix == ".md" and any(relative.is_relative_to(base) for base in DOCS):
        return path
    if any(relative.is_relative_to(base) for base in SOURCE) and (path.suffix in SOURCE_SUFFIXES or path.name == "requirements.txt"):
        return path
    return None


def guide_url(name: str) -> str:
    return f"{PREFIX}/{quote(name)}"


def link_url(href: str, source: PurePosixPath) -> str | None:
    try:
        target = urlsplit(href)
    except ValueError:
        return None
    if target.scheme or target.netloc:
        return href if target.scheme in {"http", "https", "mailto"} else None
    name = normpath(str(source.parent / unquote(target.path))) if target.path else str(source)
    if name.startswith(("/", "../")) or name == "..":
        return None
    return urlunsplit(("", "", guide_url(name), target.query, target.fragment))


def render_markdown(path: Path) -> str:
    source = PurePosixPath(path.relative_to(ROOT).as_posix())
    tokens = MARKDOWN.parse(path.read_text(encoding="utf-8"))
    anchors: set[str] = set()
    for index, token in enumerate(tokens):
        if token.type == "heading_open":
            heading = "".join(child.content for child in tokens[index + 1].children or ())
            slug = re.sub(r"[^\w -]", "", heading.lower()).strip().replace(" ", "-")
            anchor, suffix = slug, 1
            while anchor in anchors:
                anchor = f"{slug}-{suffix}"
                suffix += 1
            anchors.add(anchor)
            token.attrSet("id", anchor)
        for child in token.children or ():
            if child.type != "link_open":
                continue
            href = link_url(child.attrGet("href") or "", source)
            if href is None:
                child.attrs.pop("href", None)
            else:
                child.attrSet("href", href)
                child.attrSet("target", "_blank")
                child.attrSet("rel", "noopener noreferrer")
    return MARKDOWN.renderer.render(tokens, MARKDOWN.options, {})


def guide_page(title: str, content: str) -> HTMLResponse:
    return HTMLResponse(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)} | GenAI Lab</title><style>
body {{ margin: 0; color: #202d26; background: #f7f9f6; font: 1rem/1.6 Georgia, serif; }}
header, main {{ box-sizing: border-box; max-width: 72rem; margin: auto; padding: 1rem clamp(1rem, 5%, 3rem); }}
header {{ border-bottom: 1px solid #cbd8cf; }}
a {{ color: #086449; overflow-wrap: anywhere; }}
pre, table {{ display: block; max-width: 100%; overflow: auto; }}
pre {{ padding: 1rem; background: #e8eee8; }} code {{ overflow-wrap: anywhere; }}
th, td {{ padding: .35rem .65rem; text-align: left; border-bottom: 1px solid #cbd8cf; }}
</style></head><body><header><a href="{guide_url('README.md')}" {LINK_ATTRS}>GenAI Lab guides</a></header>
<main>{content}</main></body></html>""", headers=HEADERS)


@router.get("/{name:path}")
def guide(name: str):
    path = published_path(name or "README.md")
    if path is None:
        raise problem(404, "unknown_guide", "This guide or source file is not published.")
    if path.is_dir():
        entries = []
        for child in sorted(path.iterdir()):
            relative = child.relative_to(ROOT).as_posix()
            if published_path(relative) is not None:
                entries.append(f'<li><a href="{guide_url(relative)}" {LINK_ATTRS}>{escape(child.name)}</a></li>')
        return guide_page(path.name, f"<h1>{escape(path.name)}</h1><ul>{''.join(entries)}</ul>")
    if path.suffix == ".md":
        return guide_page(path.parent.name if path.name == "README.md" else path.stem, render_markdown(path))
    return PlainTextResponse(path.read_text(encoding="utf-8"), headers=HEADERS)