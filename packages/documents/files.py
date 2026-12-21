import hashlib
import os
import stat
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO

import pymupdf

from packages.core.settings import ROOT


MAX_BYTES = 10 * 1024 * 1024
MAX_TEXT = 1_000_000
MAX_PAGES = 200
MAX_FOLDER_ENTRIES = 256
SUFFIXES = {".txt", ".md", ".markdown", ".pdf"}

pymupdf.TOOLS.mupdf_display_errors(False)
pymupdf.TOOLS.mupdf_display_warnings(False)


class DocumentError(Exception):
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code = code
        self.status = status


def file_suffix(name: str) -> str:
    if (
        not name or len(name.encode("utf-8", errors="replace")) > 255 or name != name.strip()
        or not name.isprintable() or name in {".", ".."} or "/" in name or "\\" in name
    ):
        raise DocumentError("invalid_filename", "Use a single filename without a directory or control characters.")
    suffix = Path(name).suffix.lower()
    if suffix not in SUFFIXES:
        raise DocumentError("unsupported_type", "Choose a PDF, TXT, or Markdown file.", 415)
    return suffix


def parser_version(name: str) -> str:
    return f"pymupdf-{pymupdf.VersionBind}-v1" if file_suffix(name) == ".pdf" else "utf8-v1"


@dataclass(frozen=True)
class ParsedText:
    text: str
    page_count: int | None = None
    pages: tuple[str, ...] = ()


def parse_document(name: str, data: bytes) -> ParsedText:
    suffix = file_suffix(name)
    page_count = None
    parts = []
    if suffix == ".pdf":
        try:
            with pymupdf.open(stream=data, filetype="pdf") as pdf:
                if pdf.needs_pass:
                    raise DocumentError("encrypted_pdf", "Unlock the PDF before submitting it.")
                page_count = pdf.page_count
                if page_count > MAX_PAGES:
                    raise DocumentError("page_limit", f"PDFs are limited to {MAX_PAGES} pages.")
                characters = 0
                for page in pdf:
                    part = page.get_text(sort=True)
                    characters += len(part) + 1
                    if characters > MAX_TEXT:
                        raise DocumentError("text_limit", "Extracted text exceeds the character limit.")
                    parts.append(part)
                text = "\n".join(parts)
        except (RuntimeError, ValueError, OSError):
            raise DocumentError("invalid_pdf", "The file could not be read as a PDF.") from None
        finally:
            pymupdf.TOOLS.reset_mupdf_warnings()
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise DocumentError("invalid_text", "Save text and Markdown as UTF-8 before submitting them.") from None
        if "\0" in text:
            raise DocumentError("invalid_text", "The file has binary content; use UTF-8 text or Markdown.")
    if len(text) > MAX_TEXT:
        raise DocumentError("text_limit", "Extracted text exceeds the character limit.")
    if not text.strip():
        raise DocumentError("no_text", "No text was found. Scanned PDFs require OCR, which is not enabled.")
    return ParsedText(text, page_count, tuple(parts))


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def artifact_key(key: str) -> bool:
    return len(key) == 64 and all(character in "0123456789abcdef" for character in key)


def bounded_read(stream: BinaryIO) -> bytes:
    data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise DocumentError("file_limit", "Each file is limited to 10 MiB.", 413)
    return data


def file_signature(metadata: os.stat_result) -> tuple[int, ...]:
    return (metadata.st_dev, metadata.st_ino, metadata.st_mode, metadata.st_size,
            metadata.st_mtime_ns, metadata.st_ctime_ns)


@dataclass(frozen=True)
class Folder:
    path: Path
    descriptor: int
    entries: dict[str, os.stat_result | None]

    def signature(self) -> tuple:
        return tuple(sorted((name, file_signature(metadata) if metadata else None)
                            for name, metadata in self.entries.items()))

    def read(self, name: str) -> bytes:
        file_suffix(name)
        expected = self.entries.get(name)
        if expected is None:
            raise DocumentError("source_changed", "A source changed during the scan; scan it again.")
        if not stat.S_ISREG(expected.st_mode):
            raise DocumentError("unsafe_source", "Only regular files are read; links and directories are ignored.")
        if expected.st_size > MAX_BYTES:
            raise DocumentError("file_limit", "Each file is limited to 10 MiB.", 413)
        try:
            descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=self.descriptor)
            with os.fdopen(descriptor, "rb") as stream:
                before = os.fstat(stream.fileno())
                if file_signature(before) != file_signature(expected):
                    raise DocumentError("source_changed", "A source changed during the scan; scan it again.")
                data = bounded_read(stream)
                after = os.fstat(stream.fileno())
                current = os.stat(name, dir_fd=self.descriptor, follow_symlinks=False)
                if file_signature(before) != file_signature(after) or file_signature(before) != file_signature(current):
                    raise DocumentError("source_changed", "A source changed during the scan; scan it again.")
                return data
        except OSError:
            raise DocumentError("source_unreadable", "A source could not be read safely; review the inbox and rescan.") from None

    def missing(self, name: str) -> bool:
        if name in self.entries:
            return False
        try:
            current = self.path.stat(follow_symlinks=False)
            opened = os.fstat(self.descriptor)
            if (current.st_dev, current.st_ino) != (opened.st_dev, opened.st_ino):
                raise DocumentError("source_changed", "The inbox changed during the scan; scan it again.")
        except OSError:
            raise DocumentError("source_changed", "The inbox changed during the scan; scan it again.") from None
        try:
            os.stat(name, dir_fd=self.descriptor, follow_symlinks=False)
        except FileNotFoundError:
            return True
        except OSError:
            raise DocumentError("source_unreadable", "A source could not be reconciled; scan it again.") from None
        return False


class DocumentFiles:
    def __init__(self, environment: Mapping[str, str]):
        storage = ROOT / (environment.get("DOCUMENT_DATA_DIR") or ".local/documents")
        self.inbox = ROOT / (environment.get("DOCUMENT_WATCH_DIR") or ".local/inbox")
        try:
            resolved_storage, resolved_inbox = storage.resolve(), self.inbox.resolve()
            if resolved_storage.is_relative_to(resolved_inbox) or resolved_inbox.is_relative_to(resolved_storage):
                raise ValueError("Paths overlap")
        except (ValueError, OSError, RuntimeError):
            raise DocumentError("document_settings", "Use separate, non-overlapping data and inbox directories.", 503) from None
        self.blobs = storage / "blobs"

    def put(self, data: bytes) -> str:
        key = digest(data)
        temporary = None
        try:
            self.blobs.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.blobs.mkdir(mode=0o700, exist_ok=True)
            with NamedTemporaryFile(dir=self.blobs, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(self.blobs / key)
        except OSError:
            raise DocumentError("artifact_storage", "Cannot store a document artifact; check local data permissions.", 503) from None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return key

    def get(self, key: str) -> bytes:
        if not artifact_key(key):
            raise DocumentError("artifact_storage", "The document artifact reference is invalid.", 503)
        try:
            descriptor = os.open(self.blobs / key, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(descriptor, "rb") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise ValueError("Not a regular file")
                data = bounded_read(stream)
            if digest(data) != key:
                raise ValueError("Digest mismatch")
        except (OSError, ValueError, DocumentError):
            raise DocumentError("artifact_storage", "The saved document artifact is missing or damaged.", 503) from None
        return data

    @contextmanager
    def artifact_directory(self) -> Iterator[int | None]:
        descriptor = None
        try:
            try:
                descriptor = os.open(self.blobs, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            except FileNotFoundError:
                pass
            yield descriptor
        except OSError:
            raise DocumentError("artifact_storage", "Cannot clear managed document files; check local data permissions.", 503) from None
        finally:
            if descriptor is not None:
                os.close(descriptor)

    def artifact_keys(self) -> list[str]:
        with self.artifact_directory() as directory:
            return sorted(key for key in os.listdir(directory) if artifact_key(key)) if directory is not None else []

    def discard_artifacts(self, keys: set[str]) -> None:
        with self.artifact_directory() as directory:
            if directory is None:
                return
            for key in sorted(keys):
                if not artifact_key(key):
                    raise DocumentError("artifact_storage", "The document artifact reference is invalid.", 503)
                try:
                    os.unlink(key, dir_fd=directory)
                except FileNotFoundError:
                    pass

    @contextmanager
    def folder(self) -> Iterator[Folder]:
        descriptor = None
        try:
            self.inbox.mkdir(mode=0o700, parents=True, exist_ok=True)
            descriptor = os.open(self.inbox, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            with os.scandir(descriptor) as listing:
                entries = {}
                for count, entry in enumerate(listing, 1):
                    if count > MAX_FOLDER_ENTRIES:
                        raise DocumentError("folder_limit", f"The inbox is limited to {MAX_FOLDER_ENTRIES} entries.")
                    try:
                        entries[entry.name] = entry.stat(follow_symlinks=False)
                    except FileNotFoundError:
                        entries[entry.name] = None
        except OSError:
            if descriptor is not None:
                os.close(descriptor)
            raise DocumentError("folder_unavailable", "Cannot open the configured inbox as a regular directory.", 503) from None
        except DocumentError:
            if descriptor is not None:
                os.close(descriptor)
            raise
        try:
            yield Folder(self.inbox, descriptor, entries)
        finally:
            os.close(descriptor)