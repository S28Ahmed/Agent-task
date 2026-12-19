"""rag/loaders.py - step 1 of indexing: LOAD.

Read files into plain text. Kept deliberately small: one function per format and
a folder walker that reports what it skipped instead of failing the whole index.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path


@dataclass
class LoadedDoc:
    """One source file, already reduced to text."""

    source: str            # display name, e.g. "01_rag_pipeline.md"
    text: str
    meta: dict = field(default_factory=dict)


class _TextExtractor(HTMLParser):
    """Collect visible text from an HTML file (no external dependency)."""

    _SKIP = {"script", "style", "head"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag in {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data):
        if not self._skip_depth and data.strip():
            self.parts.append(data.strip() + " ")

    def text(self) -> str:
        raw = "".join(self.parts)
        lines = [line.strip() for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)


def load_file(path: Path) -> LoadedDoc | None:
    """Read one file. Returns None for formats we do not handle."""
    suffix = path.suffix.lower()
    try:
        if suffix in {".txt", ".md", ".markdown"}:
            text = path.read_text(encoding="utf-8", errors="replace")
        elif suffix == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            pages = []
            for number, page in enumerate(reader.pages, start=1):
                page_text = page.extract_text() or ""
                if page_text.strip():
                    pages.append(f"[page {number}]\n{page_text.strip()}")
            text = "\n\n".join(pages)
        elif suffix in {".html", ".htm"}:
            parser = _TextExtractor()
            parser.feed(path.read_text(encoding="utf-8", errors="replace"))
            text = parser.text()
        else:
            return None
    except Exception as exc:
        raise ValueError(f"{path.name}: {exc}") from exc

    text = text.strip()
    if not text:
        return None
    return LoadedDoc(source=path.name, text=text, meta={"path": str(path), "suffix": suffix})


def load_folder(folder: Path, allowed: tuple[str, ...]) -> tuple[list[LoadedDoc], list[str]]:
    """Walk a folder. Returns (documents, skipped names)."""
    docs: list[LoadedDoc] = []
    skipped: list[str] = []

    if not folder.exists():
        return docs, skipped

    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        if path.suffix.lower() not in allowed:
            skipped.append(path.name)
            continue
        try:
            doc = load_file(path)
        except ValueError:
            skipped.append(path.name)
            continue
        if doc is None:
            skipped.append(path.name)
        else:
            docs.append(doc)

    return docs, skipped
