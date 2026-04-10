# /// script
# requires-python = ">=3.12"
# dependencies = ["sentence-transformers"]
# ///
"""
Embed a single query string. Prints the embedding as a JSON array to stdout.
Used by the Bun server to embed search queries at request time.

Usage:
    uv run --script ingest/embed_query.py "search query here"
"""

import json
import sys

from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-en-v1.5")

query = sys.argv[1] if len(sys.argv) > 1 else ""
if not query:
    print("[]")
    sys.exit(0)

embedding = model.encode(query, normalize_embeddings=True)
print(json.dumps(embedding.tolist()))
