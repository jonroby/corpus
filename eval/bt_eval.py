# /// script
# requires-python = ">=3.12"
# dependencies = ["braintrust"]
# ///
"""
SCOTUS Search evaluation using Braintrust.

Wraps the existing retrieval strategies and metrics into Braintrust's Eval()
framework for tracking experiments across iterations.

Usage:
    uv run eval/bt_eval.py
"""

import json
import sqlite3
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


# ---------------------------------------------------------------------------
# Scorers
# ---------------------------------------------------------------------------

def recall_at_5(input, output, expected, **kwargs):
    return {
        "name": "Recall@5",
        "score": recall_at_k(output, expected, 5),
    }


def recall_at_10(input, output, expected, **kwargs):
    return {
        "name": "Recall@10",
        "score": recall_at_k(output, expected, 10),
    }


def recall_at_20(input, output, expected, **kwargs):
    return {
        "name": "Recall@20",
        "score": recall_at_k(output, expected, 20),
    }


def mrr_score(input, output, expected, **kwargs):
    return {
        "name": "MRR",
        "score": mrr(output, expected),
    }


def ndcg_at_10(input, output, expected, **kwargs):
    return {
        "name": "NDCG@10",
        "score": ndcg_at_k(output, expected, 10),
    }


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
    return _local.conn


def task(input):
    return retrieve_bm25(get_conn(), input["query"])


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

Eval(
    "SCOTUS Search",
    data=load_data,
    task=task,
    scores=[recall_at_5, recall_at_10, recall_at_20, mrr_score, ndcg_at_10],
    metadata={
        "strategy": "bm25",
        "top_k": 20,
    },
)
