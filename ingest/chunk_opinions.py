# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""
Chunk merits opinions into ~500-token passages with ~50-token overlap.

Respects paragraph boundaries where possible. Creates a `chunks` table
in the database for use by the embedding pipeline.

Usage:
    uv run --script ingest/chunk_opinions.py [--db db/scotus.db]
"""

import argparse
import sqlite3
from pathlib import Path

EVAL_DIR = Path(__file__).parent
PROJECT_DIR = EVAL_DIR.parent
DEFAULT_DB = PROJECT_DIR / "db" / "scotus.db"

TARGET_TOKENS = 500
OVERLAP_TOKENS = 50
# Rough approximation: 1 token ≈ 4 characters for English text
CHARS_PER_TOKEN = 4
TARGET_CHARS = TARGET_TOKENS * CHARS_PER_TOKEN
OVERLAP_CHARS = OVERLAP_TOKENS * CHARS_PER_TOKEN


def ensure_table(conn: sqlite3.Connection):
    conn.executescript("""
        DROP TABLE IF EXISTS chunks;
        CREATE TABLE chunks (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            opinion_id  INTEGER NOT NULL REFERENCES opinions(id),
            chunk_index INTEGER NOT NULL,
            start_offset INTEGER NOT NULL,
            end_offset  INTEGER NOT NULL,
            text        TEXT NOT NULL,
            embedding   BLOB
        );
        CREATE INDEX idx_chunks_opinion_id ON chunks(opinion_id);
    """)


def split_into_paragraphs(text: str) -> list[str]:
    """Split text on double newlines, filtering empty paragraphs."""
    paragraphs = text.split("\n\n")
    return [p.strip() for p in paragraphs if p.strip()]


def chunk_text(text: str) -> list[tuple[int, int, str]]:
    """
    Split text into chunks of ~TARGET_CHARS with ~OVERLAP_CHARS overlap.
    Tries to break at paragraph boundaries. Returns (start_offset, end_offset, chunk_text).
    """
    paragraphs = split_into_paragraphs(text)
    if not paragraphs:
        return []

    chunks = []
    current_parts: list[str] = []
    current_len = 0
    current_start = 0
    text_pos = 0  # tracks position in original text

    for para in paragraphs:
        # Find this paragraph's position in original text
        para_start = text.find(para, text_pos)
        if para_start == -1:
            para_start = text_pos
        para_end = para_start + len(para)

        if current_len + len(para) > TARGET_CHARS and current_parts:
            # Emit current chunk
            chunk_text_str = "\n\n".join(current_parts)
            chunk_start = text.find(current_parts[0], current_start)
            if chunk_start == -1:
                chunk_start = current_start
            chunk_end = chunk_start + len(chunk_text_str)
            chunks.append((chunk_start, chunk_end, chunk_text_str))

            # Overlap: keep trailing paragraphs that fit within OVERLAP_CHARS
            overlap_parts = []
            overlap_len = 0
            for p in reversed(current_parts):
                if overlap_len + len(p) > OVERLAP_CHARS:
                    break
                overlap_parts.insert(0, p)
                overlap_len += len(p)

            current_parts = overlap_parts + [para]
            current_len = overlap_len + len(para)
            current_start = para_start - overlap_len if overlap_len > 0 else para_start
        else:
            if not current_parts:
                current_start = para_start
            current_parts.append(para)
            current_len += len(para)

        text_pos = para_end

    # Emit final chunk
    if current_parts:
        chunk_text_str = "\n\n".join(current_parts)
        chunk_start = text.find(current_parts[0], current_start)
        if chunk_start == -1:
            chunk_start = current_start
        chunk_end = chunk_start + len(chunk_text_str)
        chunks.append((chunk_start, chunk_end, chunk_text_str))

    return chunks


def main():
    parser = argparse.ArgumentParser(description="Chunk merits opinions")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    args = parser.parse_args()

    conn = sqlite3.connect(str(args.db))
    conn.execute("PRAGMA journal_mode=WAL")

    ensure_table(conn)

    rows = conn.execute(
        "SELECT id, opinion_text FROM opinions WHERE is_merits = 1 AND opinion_text IS NOT NULL"
    ).fetchall()

    print(f"Chunking {len(rows)} merits opinions...")

    total_chunks = 0
    batch = []

    for i, (opinion_id, text) in enumerate(rows):
        chunks = chunk_text(text)
        for chunk_idx, (start, end, chunk_str) in enumerate(chunks):
            batch.append((opinion_id, chunk_idx, start, end, chunk_str))

        total_chunks += len(chunks)

        if len(batch) >= 5000:
            conn.executemany(
                "INSERT INTO chunks (opinion_id, chunk_index, start_offset, end_offset, text) VALUES (?, ?, ?, ?, ?)",
                batch,
            )
            conn.commit()
            batch = []

        if (i + 1) % 5000 == 0:
            print(f"  {i + 1}/{len(rows)} opinions → {total_chunks} chunks so far")

    if batch:
        conn.executemany(
            "INSERT INTO chunks (opinion_id, chunk_index, start_offset, end_offset, text) VALUES (?, ?, ?, ?, ?)",
            batch,
        )
        conn.commit()

    count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    print(f"Done. {count} chunks from {len(rows)} opinions.")
    conn.close()


if __name__ == "__main__":
    main()
