# /// script
# requires-python = ">=3.12"
# dependencies = ["braintrust", "sentence-transformers", "sqlite-vec"]
# ///
"""
SCOTUS Search evaluation using Braintrust.

Wraps the existing retrieval strategies and metrics into Braintrust's Eval()
framework for tracking experiments across iterations.

Usage:
    uv run --script eval/bt_eval.py [--strategy bm25|semantic]
"""

import argparse
import json
import sqlite3
import struct
import threading
from pathlib import Path

from braintrust import Eval

from metrics import recall_at_k, mrr, ndcg_at_k

EVAL_DIR = Path(__file__).parent
PROJECT_DIR = EVAL_DIR.parent
DEFAULT_DB = PROJECT_DIR / "db" / "scotus.db"


# ---------------------------------------------------------------------------
# Retrieval strategies
# ---------------------------------------------------------------------------

def sanitize_fts_query(raw: str) -> str:
    tokens = raw.strip().split()
    if not tokens:
        return '""'
    return " ".join(f'"{t}"' for t in tokens)


def retrieve_bm25(conn: sqlite3.Connection, query: str, top_k: int = 20) -> list[int]:
    fts_query = sanitize_fts_query(query)
    rows = conn.execute(
        """
        SELECT opinions_fts.rowid AS opinion_id
        FROM opinions_fts
        WHERE opinions_fts MATCH ?
        ORDER BY bm25(opinions_fts)
        LIMIT ?
        """,
        (fts_query, top_k),
    ).fetchall()
    return [r[0] for r in rows]


def retrieve_semantic(conn: sqlite3.Connection, query: str, top_k: int = 20) -> list[int]:
    from sentence_transformers import SentenceTransformer

    if not hasattr(retrieve_semantic, "_model"):
        retrieve_semantic._model = SentenceTransformer("BAAI/bge-small-en-v1.5")

    embedding = retrieve_semantic._model.encode(query, normalize_embeddings=True)
    blob = struct.pack(f"<{len(embedding)}f", *embedding.tolist())

    rows = conn.execute(
        """
        SELECT ch.opinion_id
        FROM chunks_vec cv
        JOIN chunks ch ON ch.id = cv.chunk_id
        WHERE cv.embedding MATCH ?
          AND cv.k = ?
        ORDER BY cv.distance
        """,
        (blob, top_k * 3),
    ).fetchall()

    seen = set()
    opinion_ids = []
    for (oid,) in rows:
        if oid not in seen:
            seen.add(oid)
            opinion_ids.append(oid)
        if len(opinion_ids) >= top_k:
            break

    return opinion_ids


RRF_K = 60


def fusion_rrf(lists: list[list[int]]) -> list[int]:
    scores: dict[int, float] = {}
    for ranked in lists:
        for rank, oid in enumerate(ranked):
            scores[oid] = scores.get(oid, 0) + 1 / (RRF_K + rank + 1)
    return [oid for oid, _ in sorted(scores.items(), key=lambda x: -x[1])]


def retrieve_hybrid(conn: sqlite3.Connection, query: str, top_k: int = 20) -> list[int]:
    bm25_ids = retrieve_bm25(conn, query, 50)
    semantic_ids = retrieve_semantic(conn, query, 50)
    fused = fusion_rrf([bm25_ids, semantic_ids])
    return fused[:top_k]


STRATEGIES = {
    "bm25": retrieve_bm25,
    "semantic": retrieve_semantic,
    "hybrid": retrieve_hybrid,
}


# ---------------------------------------------------------------------------
# Scorers
# ---------------------------------------------------------------------------

def recall_at_5(input, output, expected, **kwargs):
    return {"name": "Recall@5", "score": recall_at_k(output, expected, 5)}

def recall_at_10(input, output, expected, **kwargs):
    return {"name": "Recall@10", "score": recall_at_k(output, expected, 10)}

def recall_at_20(input, output, expected, **kwargs):
    return {"name": "Recall@20", "score": recall_at_k(output, expected, 20)}

def mrr_score(input, output, expected, **kwargs):
    return {"name": "MRR", "score": mrr(output, expected)}

def ndcg_at_10(input, output, expected, **kwargs):
    return {"name": "NDCG@10", "score": ndcg_at_k(output, expected, 10)}


# ---------------------------------------------------------------------------
# Data + Task
# ---------------------------------------------------------------------------

def load_data():
    with open(EVAL_DIR / "queries.json") as f:
        data = json.load(f)

    return [
        {
            "input": {
                "query": q["query"],
                "category": q["category"],
                "id": q["id"],
            },
            "expected": q["ideal_opinion_ids"],
        }
        for q in data["queries"]
    ]


_local = threading.local()


def get_conn() -> sqlite3.Connection:
    if not hasattr(_local, "conn"):
        _local.conn = sqlite3.connect(str(DEFAULT_DB))
        _local.conn.execute("PRAGMA journal_mode=WAL")
        _local.conn.enable_load_extension(True)
        import sqlite_vec
        sqlite_vec.load(_local.conn)
        _local.conn.enable_load_extension(False)
    return _local.conn


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser()
parser.add_argument("--strategy", type=str, default="bm25", choices=list(STRATEGIES.keys()))
args, _ = parser.parse_known_args()

retrieve_fn = STRATEGIES[args.strategy]


def task(input):
    return retrieve_fn(get_conn(), input["query"])


Eval(
    "SCOTUS Search",
    data=load_data,
    task=task,
    scores=[recall_at_5, recall_at_10, recall_at_20, mrr_score, ndcg_at_10],
    metadata={
        "strategy": args.strategy,
        "top_k": 20,
    },
)
