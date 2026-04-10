# /// script
# requires-python = ">=3.12"
# dependencies = ["sentence-transformers"]
# ///
"""
Embed chunks using BAAI/bge-small-en-v1.5 (384-dim).

Stores embeddings as little-endian float32 BLOBs in the chunks.embedding column.
Supports resumption — skips chunks that already have embeddings.

Usage:
    uv run --script ingest/embed_chunks.py [--db db/scotus.db] [--batch-size 256]
"""

import argparse
import sqlite3
import struct
import time
from pathlib import Path

from sentence_transformers import SentenceTransformer

PROJECT_DIR = Path(__file__).parent.parent
DEFAULT_DB = PROJECT_DIR / "db" / "scotus.db"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
DIMENSIONS = 384


def embed_to_blob(embedding: list[float]) -> bytes:
    """Convert a float list to a little-endian float32 BLOB for sqlite-vec."""
    return struct.pack(f"<{len(embedding)}f", *embedding)


def main():
    parser = argparse.ArgumentParser(description="Embed chunks with sentence-transformers")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    conn = sqlite3.connect(str(args.db))
    conn.execute("PRAGMA journal_mode=WAL")

    # Count work
    total = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    done = conn.execute("SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL").fetchone()[0]
    remaining = total - done

    if remaining == 0:
        print(f"All {total} chunks already embedded. Nothing to do.")
        return

    print(f"Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    print(f"Embedding {remaining} chunks ({done} already done, {total} total)")
    print(f"Batch size: {args.batch_size}")

    t0 = time.perf_counter()
    processed = 0

    while True:
        rows = conn.execute(
            "SELECT id, text FROM chunks WHERE embedding IS NULL LIMIT ?",
            (args.batch_size,),
        ).fetchall()

        if not rows:
            break

        ids = [r[0] for r in rows]
        texts = [r[1] for r in rows]

        embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

        updates = [(embed_to_blob(emb.tolist()), chunk_id) for emb, chunk_id in zip(embeddings, ids)]
        conn.executemany("UPDATE chunks SET embedding = ? WHERE id = ?", updates)
        conn.commit()

        processed += len(rows)
        elapsed = time.perf_counter() - t0
        rate = processed / elapsed
        eta = (remaining - processed) / rate if rate > 0 else 0

        print(f"  {processed}/{remaining}  ({rate:.0f} chunks/s, ETA {eta / 60:.1f}m)")

    elapsed = time.perf_counter() - t0
    print(f"Done. Embedded {processed} chunks in {elapsed / 60:.1f} minutes.")
    conn.close()


if __name__ == "__main__":
    main()
