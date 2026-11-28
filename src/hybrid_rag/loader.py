"""Document loading: reads .md, .txt and .pdf files into Document objects."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED = {".md", ".txt", ".pdf"}


@dataclass
class Document:
    text: str
    metadata: dict = field(default_factory=dict)


def _read(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8")


def load_documents(folder: str | Path) -> list[Document]:
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Document folder not found: {folder}")
    docs = []
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED):
        text = _read(path).strip()
        if text:
            title = next((ln.lstrip("# ").strip() for ln in text.splitlines() if ln.strip()), path.stem)
            docs.append(Document(text, {"source": path.name, "title": title}))
    if not docs:
        raise ValueError(f"No .md/.txt/.pdf documents found in {folder}")
    return docs
