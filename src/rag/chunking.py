"""Split local Markdown documents into embedding-ready chunks.

This is the chunking step for the future vector-search pipeline (see
src/rag/embeddings.py) — it calls no embedding API and doesn't touch the
keyword retriever in src/rag/retriever.py. Given a folder of Markdown
files, `load_and_chunk_documents()` returns a flat list of
{"id", "text", "metadata"} dicts, ready to hand to a vector store's add()
call once a Chroma/Pinecone retriever exists to do that.
"""

from __future__ import annotations

import re
from pathlib import Path

TARGET_MIN_CHARS = 500
TARGET_MAX_CHARS = 800

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_TITLE_RE = re.compile(r"^#\s+(.+)$", flags=re.MULTILINE)


def _pack(units: list[str], separator: str, target_max: int) -> list[str]:
    """Greedily join `units` with `separator`, flushing a chunk once adding the next
    unit would exceed `target_max`. A single unit longer than target_max on its own
    is kept whole rather than cut mid-word."""
    packed: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}{separator}{unit}" if current else unit
        if len(candidate) <= target_max:
            current = candidate
        else:
            if current:
                packed.append(current)
            current = unit
    if current:
        packed.append(current)
    return packed


def _split_into_chunks(text: str, target_max: int = TARGET_MAX_CHARS) -> list[str]:
    """Split `text` into pieces of roughly `target_max` characters or fewer.

    Text already at or under the target is returned as a single chunk
    unchanged — a short section isn't padded up to TARGET_MIN_CHARS by
    merging in unrelated content, since that would blur which section/title
    a chunk actually belongs to. Longer text is split on paragraph breaks
    first, packing paragraphs together up to the target size; a paragraph
    that's still too long on its own is split further by sentence.
    """
    if len(text) <= target_max:
        return [text]

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = _pack(paragraphs, "\n\n", target_max)

    final_chunks: list[str] = []
    for chunk in chunks:
        if len(chunk) <= target_max:
            final_chunks.append(chunk)
        else:
            sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(chunk) if s.strip()]
            final_chunks.extend(_pack(sentences, " ", target_max))

    return final_chunks


def _extract_title(text: str) -> str | None:
    """Return the text of the document's first '# ' (H1) heading, if any."""
    match = _TITLE_RE.search(text)
    return match.group(1).strip() if match else None


def _split_into_sections(text: str) -> list[tuple[str | None, str]]:
    """Split markdown text into (section_heading, section_text) pairs on '## ' boundaries.

    `section_heading` is the text of the '## ' line, or None for content
    before the first one (typically the '# ' title and an intro paragraph).
    """
    sections: list[tuple[str | None, str]] = []
    for raw in re.split(r"\n(?=## )", text):
        raw = raw.strip()
        if not raw:
            continue
        if raw.startswith("## "):
            heading_line, _, body = raw.partition("\n")
            sections.append((heading_line[3:].strip(), body.strip()))
        else:
            sections.append((None, raw))
    return sections


def load_and_chunk_documents(docs_path: str) -> list[dict]:
    """Load every *.md file in `docs_path` and split it into embedding-ready chunks.

    Returns a flat list of:
        {
            "id": "gdp_growth.md::0",
            "text": "...",
            "metadata": {"source": "gdp_growth.md", "chunk_id": 0, "title": "GDP growth rate"},
        }

    `metadata["title"]` is the chunk's nearest '## ' section heading, or the
    document's '# ' title if the chunk comes from before any '## ' section,
    or None if the file has neither. `chunk_id` restarts at 0 for each file.
    """
    chunks: list[dict] = []

    for path in sorted(Path(docs_path).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        document_title = _extract_title(text)
        # Drop the bare '# Title' line before splitting into sections, so a
        # document with no intro paragraph (title immediately followed by a
        # '## ' section) doesn't produce a spurious chunk containing nothing
        # but the title itself — it's already captured as metadata below.
        body_text = _TITLE_RE.sub("", text, count=1) if document_title else text
        chunk_id = 0

        for section_heading, section_text in _split_into_sections(body_text):
            title = section_heading or document_title
            for piece in _split_into_chunks(section_text):
                chunks.append(
                    {
                        "id": f"{path.name}::{chunk_id}",
                        "text": piece,
                        "metadata": {
                            "source": path.name,
                            "chunk_id": chunk_id,
                            "title": title,
                        },
                    }
                )
                chunk_id += 1

    return chunks
