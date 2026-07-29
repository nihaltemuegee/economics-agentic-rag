from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from src.config import get_settings


@dataclass
class Document:
    """A retrieved chunk: its text plus where it came from."""

    page_content: str
    metadata: dict = field(default_factory=dict)


class SimpleMarkdownRetriever:
    """Keyword-overlap retriever over local markdown files.

    No vector store, no embeddings, no external service. It splits each
    markdown file on "## " headings and scores chunks by how many query
    words appear in them. This is intentionally simple so a beginner can
    read the whole retrieval pipeline in one file. Swap this out for a
    FAISS or other vector-store retriever later without changing the graph.
    """

    def __init__(self, docs_path: str):
        self.documents = self._load_documents(docs_path)

    @staticmethod
    def _load_documents(docs_path: str) -> List[Document]:
        docs: List[Document] = []
        for path in sorted(Path(docs_path).glob("*.md")):
            text = path.read_text(encoding="utf-8")
            chunks = [chunk.strip() for chunk in re.split(r"\n(?=## )", text) if chunk.strip()]
            for index, chunk in enumerate(chunks):
                docs.append(
                    Document(
                        page_content=chunk,
                        metadata={"source": path.name, "chunk": index},
                    )
                )
        return docs

    def invoke(self, query: str) -> List[Document]:
        terms = [t.lower() for t in re.findall(r"[A-Za-z][A-Za-z0-9]+", query)]
        scored = []
        for doc in self.documents:
            content = doc.page_content.lower()
            score = sum(content.count(term) for term in terms)
            if score > 0:
                scored.append((score, doc))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [doc for _, doc in scored[:5]] or self.documents[:3]


def get_retriever() -> SimpleMarkdownRetriever:
    settings = get_settings()
    return SimpleMarkdownRetriever(settings.sample_docs_path)
