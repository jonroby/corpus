# /// script
# requires-python = ">=3.12"
# dependencies = ["braintrust", "sentence-transformers", "sqlite-vec", "anthropic"]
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


def parse_query_with_llm(query: str) -> dict:
    import anthropic
    client = anthropic.Anthropic()
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=200,
        system="""You extract structured filters from natural language queries about Supreme Court opinions.
Extract: author (justice last name or null), date_from (YYYY-MM-DD or null), date_to (YYYY-MM-DD or null),
opinion_type (majority/dissent/concurrence/concurrence_in_part or null), search_query (remaining content query).
Use implicit dates: Warren Court 1953-1969, Burger Court 1969-1986, Rehnquist Court 1986-2005, Roberts Court 2005-present.
Respond with ONLY valid JSON.""",
        messages=[{"role": "user", "content": query}],
    )
    import json as _json
    try:
        return _json.loads(response.content[0].text)
    except Exception:
        return {"search_query": query}


def retrieve_hybrid_meta(conn: sqlite3.Connection, query: str, top_k: int = 20) -> list[int]:
    parsed = parse_query_with_llm(query)
    search_q = parsed.get("search_query", query)
    author = parsed.get("author")
    opinion_type = parsed.get("opinion_type")
    date_from = parsed.get("date_from")
    date_to = parsed.get("date_to")

    # Filtered BM25
    fts_query = sanitize_fts_query(search_q)
    bm25_sql = """
        SELECT o.id FROM opinions_fts
        JOIN opinions o ON o.id = opinions_fts.rowid
        JOIN cases c ON c.id = o.case_id
        WHERE opinions_fts MATCH ?
    """
    params: list = [fts_query]
    if author:
        bm25_sql += " AND o.author_str LIKE ?"
        params.append(f"%{author}%")
    if opinion_type:
        bm25_sql += " AND o.type = ?"
        params.append(opinion_type)
    if date_from:
        bm25_sql += " AND c.date_filed >= ?"
        params.append(date_from)
    if date_to:
        bm25_sql += " AND c.date_filed <= ?"
        params.append(date_to)
    bm25_sql += " ORDER BY bm25(opinions_fts) LIMIT ?"
    params.append(50)
    bm25_ids = [r[0] for r in conn.execute(bm25_sql, params).fetchall()]

    # Filtered semantic
    semantic_ids = retrieve_semantic(conn, search_q, 50)
    if author or opinion_type or date_from or date_to:
        filtered = []
        for oid in semantic_ids:
            row = conn.execute(
                "SELECT o.author_str, o.type, c.date_filed FROM opinions o JOIN cases c ON c.id = o.case_id WHERE o.id = ?",
                (oid,),
            ).fetchone()
            if not row:
                continue
            if author and author.lower() not in (row[0] or "").lower():
                continue
            if opinion_type and row[1] != opinion_type:
                continue
            if date_from and row[2] < date_from:
                continue
            if date_to and row[2] > date_to:
                continue
            filtered.append(oid)
        semantic_ids = filtered

    fused = fusion_rrf([bm25_ids, semantic_ids[:50]])
    return fused[:top_k]


def retrieve_hybrid_reranked(conn: sqlite3.Connection, query: str, top_k: int = 20) -> list[int]:
    from sentence_transformers import CrossEncoder

    if not hasattr(retrieve_hybrid_reranked, "_reranker"):
        retrieve_hybrid_reranked._reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    candidates = retrieve_hybrid_meta(conn, query, 100)
    if not candidates:
        return []

    parsed = parse_query_with_llm(query)
    rerank_query = parsed.get("search_query", query)

    texts = []
    for oid in candidates:
        chunks = conn.execute(
            "SELECT text FROM chunks WHERE opinion_id = ? ORDER BY chunk_index LIMIT 3",
            (oid,),
        ).fetchall()
        text = " ".join(c[0] for c in chunks)[:1500]
        texts.append(text)

    pairs = [[rerank_query, t] for t in texts]
    scores = retrieve_hybrid_reranked._reranker.predict(pairs)

    ranked = sorted(zip(candidates, scores), key=lambda x: -x[1])
    return [oid for oid, _ in ranked[:top_k]]


STRATEGIES = {
    "bm25": retrieve_bm25,
    "semantic": retrieve_semantic,
    "hybrid": retrieve_hybrid,
    "hybrid_meta": retrieve_hybrid_meta,
    "hybrid_reranked": retrieve_hybrid_reranked,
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
