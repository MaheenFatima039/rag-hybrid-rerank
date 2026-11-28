"""Structure-aware chunking.

1. Split each document at Markdown headings, so every chunk belongs to one section
   and keeps its section title as metadata (and as a prefix in the text, which
   helps both BM25 and the embedding model).
2. Long sections are packed line by line into chunks of at most `max_chars`.
   When a section contains a Markdown table, the table header is repeated in
   every chunk, so each row keeps its column names (for example "Code | Message").
3. Consecutive chunks of the same section share `overlap_lines` lines of context.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .loader import Document

HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass
class Chunk:
    id: int
    text: str
    metadata: dict


def _sections(text: str) -> list[tuple[str, list[str]]]:
    sections, title, lines = [], "", []
    for line in text.splitlines():
        m = HEADING.match(line)
        if m:
            if any(l.strip() for l in lines):
                sections.append((title, lines))
            title, lines = m.group(2).strip(), []
        else:
            lines.append(line)
    if any(l.strip() for l in lines):
        sections.append((title, lines))
    return sections


def _table_header(lines: list[str]) -> list[str]:
    for i in range(len(lines) - 1):
        if lines[i].lstrip().startswith("|") and re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1]):
            return [lines[i], lines[i + 1]]
    return []


def chunk_documents(docs: list[Document], max_chars: int = 600, overlap_lines: int = 1) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        for section, lines in _sections(doc.text):
            header = _table_header(lines)
            body = [l for l in lines if l.strip() and l not in header]
            title = doc.metadata["title"]
            prefix = f"{title} > {section}\n" if section and section != title else f"{title}\n"
            current: list[str] = []

            def flush():
                if current:
                    text = prefix + "\n".join((header if any(l.lstrip().startswith("|") for l in current) else []) + current)
                    chunks.append(Chunk(len(chunks), text.strip(), {**doc.metadata, "section": section}))

            for line in body:
                size = len(prefix) + sum(len(l) + 1 for l in header + current + [line])
                if current and size > max_chars:
                    flush()
                    current = current[-overlap_lines:] if overlap_lines else []
                current.append(line)
            flush()
    return chunks
