"""One-time (or on-demand) script to build the Pinecone index from data/economic_docs.

Run with:
    python scripts/build_pinecone_index.py

Needs PINECONE_API_KEY and OPENAI_API_KEY configured in .env, and the
optional vector dependencies installed:
    pip install -r requirements.txt -r requirements-vector.txt

See README.md's Pinecone section for details.
"""

from __future__ import annotations

import sys
from pathlib import Path

# So `python scripts/build_pinecone_index.py` finds `src` regardless of the
# current working directory it's launched from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from src.rag.pinecone_store import build_pinecone_index  # noqa: E402

if __name__ == "__main__":
    result = build_pinecone_index()

    if result["error"] is not None:
        print(f"Failed to build the Pinecone index: {result['error']}")
        sys.exit(1)

    print(f"Upserted {result['upserted']} chunks into the Pinecone index.")
