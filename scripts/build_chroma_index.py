"""One-time (or on-demand) script to build the Chroma index from data/economic_docs.

Run with:
    python scripts/build_chroma_index.py

No Chroma-specific key needed — it's a local, on-disk index, not a cloud
service. Embedding needs either OPENAI_API_KEY (EMBEDDING_PROVIDER=openai,
the default — costs API credits) or nothing at all (EMBEDDING_PROVIDER=local
— free, runs on this machine, ~80MB model download on first use). Needs the
optional vector dependencies installed either way:
    pip install -r requirements.txt -r requirements-vector.txt

See README.md's Chroma section for details.
"""

from __future__ import annotations

import sys
from pathlib import Path

# So `python scripts/build_chroma_index.py` finds `src` regardless of the
# current working directory it's launched from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from src.config import get_settings  # noqa: E402
from src.rag.chroma_store import build_chroma_index  # noqa: E402
from src.rag.embeddings import LOCAL_EMBEDDING_MODEL  # noqa: E402

if __name__ == "__main__":
    settings = get_settings()
    model_label = LOCAL_EMBEDDING_MODEL if settings.embedding_provider == "local" else settings.openai_embedding_model
    print(f"Embedding provider: {settings.embedding_provider} ({model_label})")

    result = build_chroma_index(on_progress=print)

    if result["error"] is not None:
        print(f"Failed to build the Chroma index: {result['error']}")
        sys.exit(1)

    print(f"Completed successfully — upserted {result['upserted']} chunks into the Chroma index.")
