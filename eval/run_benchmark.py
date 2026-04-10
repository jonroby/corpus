# /// script
# requires-python = ">=3.12"
# dependencies = ["sentence-transformers", "sqlite-vec", "anthropic"]
# ///
"""
SCOTUS RAG benchmark runner.

Loads test queries from eval/queries.json, runs each through every registered
retrieval strategy, stores per-query results in benchmark_runs and aggregate
metrics in benchmark_summary, then prints a comparison table.

Usage:
    uv run eval/run_benchmark.py [--db db/scotus.db] [--strategy bm25] [--top-k 20]
"""

import argparse
import json
import os
import sqlite3
import subprocess
import time
import uuid
from pathlib import Path

from metrics import compute_all_metrics, aggregate_metrics, aggregate_by_category

EVAL_DIR = Path(__file__).parent
PROJECT_DIR = EVAL_DIR.parent
DEFAULT_DB = PROJECT_DIR / "db" / "scotus.db"


# ---------------------------------------------------------------------------
# Database setup
# ---------------------------------------------------------------------------

def ensure_tables(conn: sqlite3.Connection):
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS benchmark_runs (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id      TEXT NOT NULL,
            strategy    TEXT NOT NULL,
            query_id    TEXT NOT NULL,
            query_text  TEXT NOT NULL,
            category    TEXT NOT NULL,
            retrieved_ids TEXT NOT NULL,   -- JSON array of opinion IDs
            latency_ms  REAL NOT NULL,
            recall_at_5  REAL,
            recall_at_10 REAL,
            recall_at_20 REAL,
            mrr          REAL,
            ndcg_at_10   REAL,
            timestamp   TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS benchmark_summary (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id      TEXT NOT NULL,
            strategy    TEXT NOT NULL,
            category    TEXT,             -- NULL = overall aggregate
            num_queries INTEGER NOT NULL,
            recall_at_5  REAL,
            recall_at_10 REAL,
            recall_at_20 REAL,
            mrr          REAL,
            ndcg_at_10   REAL,
            avg_latency_ms REAL,
            p95_latency_ms REAL,
            git_sha     TEXT,
            query_set_version INTEGER,
            timestamp   TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE INDEX IF NOT EXISTS idx_benchmark_runs_run_id ON benchmark_runs(run_id);
        CREATE INDEX IF NOT EXISTS idx_benchmark_summary_strategy ON benchmark_summary(strategy);
    """)


# ---------------------------------------------------------------------------
# Retrieval strategies
# ---------------------------------------------------------------------------

def sanitize_fts_query(raw: str) -> str:
    """Wrap each token in double quotes to prevent FTS5 syntax errors."""
    tokens = raw.strip().split()
    if not tokens:
        return '""'
    return " ".join(f'"{t}"' for t in tokens)


def strategy_bm25(conn: sqlite3.Connection, query: str, top_k: int) -> list[int]:
    """BM25 retrieval via FTS5."""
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


def strategy_semantic(conn: sqlite3.Connection, query: str, top_k: int) -> list[int]:
    """Semantic retrieval via sqlite-vec + sentence-transformers."""
    from sentence_transformers import SentenceTransformer
    import struct

    if not hasattr(strategy_semantic, "_model"):
        strategy_semantic._model = SentenceTransformer("BAAI/bge-small-en-v1.5")

    embedding = strategy_semantic._model.encode(query, normalize_embeddings=True)
    blob = struct.pack(f"<{len(embedding)}f", *embedding.tolist())

    rows = conn.execute(
        """
        SELECT
            ch.opinion_id
        FROM chunks_vec cv
        JOIN chunks ch ON ch.id = cv.chunk_id
        WHERE cv.embedding MATCH ?
          AND cv.k = ?
        ORDER BY cv.distance
        """,
        (blob, top_k * 3),
    ).fetchall()

    # Deduplicate by opinion_id, preserving rank order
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


def strategy_hybrid_rrf(conn: sqlite3.Connection, query: str, top_k: int) -> list[int]:
    """Hybrid retrieval: BM25 + semantic combined with Reciprocal Rank Fusion."""
    bm25_ids = strategy_bm25(conn, query, 50)
    semantic_ids = strategy_semantic(conn, query, 50)
    fused = fusion_rrf([bm25_ids, semantic_ids])
    return fused[:top_k]


def parse_query_with_llm(query: str) -> dict:
    """Use Claude Sonnet to extract structured filters from a query."""
    import anthropic

    client = anthropic.Anthropic()
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=200,
        system="""You extract structured filters from natural language queries about Supreme Court opinions.

Given a user query, extract:
- author: Justice last name if mentioned. Null if not mentioned.
- date_from: Start date in YYYY-MM-DD format. Null if not mentioned. Use implicit dates:
  Warren Court: 1953-10-05 to 1969-06-23, Burger Court: 1969-06-23 to 1986-09-26,
  Rehnquist Court: 1986-09-26 to 2005-09-29, Roberts Court: 2005-09-29 to 2026-12-31.
- date_to: End date in YYYY-MM-DD. Null if not mentioned.
- opinion_type: One of "majority", "dissent", "concurrence", "concurrence_in_part", or null.
- search_query: The remaining content query with metadata signals removed.

Respond with ONLY valid JSON, no markdown.""",
        messages=[{"role": "user", "content": query}],
    )
    text = response.content[0].text if response.content else "{}"
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"search_query": query}


def strategy_hybrid_meta(conn: sqlite3.Connection, query: str, top_k: int) -> list[int]:
    """Hybrid retrieval with LLM-based metadata extraction and pre-filtering."""
    parsed = parse_query_with_llm(query)
    search_q = parsed.get("search_query", query)
    author = parsed.get("author")
    opinion_type = parsed.get("opinion_type")
    date_from = parsed.get("date_from")
    date_to = parsed.get("date_to")

    # Filtered BM25
    fts_query = sanitize_fts_query(search_q)
    bm25_sql = """
        SELECT o.id AS opinion_id
        FROM opinions_fts
        JOIN opinions o ON o.id = opinions_fts.rowid
        JOIN cases c ON c.id = o.case_id
        WHERE opinions_fts MATCH ?
    """
    bm25_params: list = [fts_query]
    if author:
        bm25_sql += " AND o.author_str LIKE ?"
        bm25_params.append(f"%{author}%")
    if opinion_type:
        bm25_sql += " AND o.type = ?"
        bm25_params.append(opinion_type)
    if date_from:
        bm25_sql += " AND c.date_filed >= ?"
        bm25_params.append(date_from)
    if date_to:
        bm25_sql += " AND c.date_filed <= ?"
        bm25_params.append(date_to)
    bm25_sql += " ORDER BY bm25(opinions_fts) LIMIT ?"
    bm25_params.append(50)

    bm25_ids = [r[0] for r in conn.execute(bm25_sql, bm25_params).fetchall()]

    # Filtered semantic
    semantic_ids = strategy_semantic(conn, search_q, 50)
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


def strategy_hybrid_reranked(conn: sqlite3.Connection, query: str, top_k: int) -> list[int]:
    """Hybrid + metadata + cross-encoder reranking."""
    from sentence_transformers import CrossEncoder

    if not hasattr(strategy_hybrid_reranked, "_reranker"):
        strategy_hybrid_reranked._reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    # Get top-100 candidates from metadata-aware hybrid
    candidates = strategy_hybrid_meta(conn, query, 100)

    if not candidates:
        return []

    # Fetch text for reranking (first few chunks per opinion)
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

    # Rerank
    pairs = [[rerank_query, t] for t in texts]
    scores = strategy_hybrid_reranked._reranker.predict(pairs)

    # Sort by score descending
    ranked = sorted(zip(candidates, scores), key=lambda x: -x[1])
    return [oid for oid, _ in ranked[:top_k]]


STRATEGIES = {
    "bm25": strategy_bm25,
    "semantic": strategy_semantic,
    "hybrid": strategy_hybrid_rrf,
    "hybrid_meta": strategy_hybrid_meta,
    "hybrid_reranked": strategy_hybrid_reranked,
}


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def load_queries(path: Path) -> list[dict]:
    with open(path) as f:
        data = json.load(f)
    return data["queries"]


def get_git_sha() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, cwd=PROJECT_DIR,
        )
        return result.stdout.strip() or None
    except Exception:
        return None


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    sorted_v = sorted(values)
    k = (len(sorted_v) - 1) * (p / 100.0)
    f = int(k)
    c = f + 1
    if c >= len(sorted_v):
        return sorted_v[-1]
    return sorted_v[f] + (k - f) * (sorted_v[c] - sorted_v[f])


def run_benchmark(
    db_path: Path,
    strategy_names: list[str],
    top_k: int,
) -> str:
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.enable_load_extension(True)
    import sqlite_vec
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    ensure_tables(conn)

    queries = load_queries(EVAL_DIR / "queries.json")
    run_id = uuid.uuid4().hex[:12]
    git_sha = get_git_sha()
    query_set_version = 1

    print(f"\n{'='*70}")
    print(f"  Benchmark run: {run_id}")
    print(f"  Git SHA: {git_sha or 'unknown'}")
    print(f"  Queries: {len(queries)}  |  Top-K: {top_k}")
    print(f"{'='*70}\n")

    for strategy_name in strategy_names:
        strategy_fn = STRATEGIES[strategy_name]
        print(f"Strategy: {strategy_name}")
        print(f"{'-'*60}")

        per_query_metrics: list[dict[str, float]] = []
        category_results: list[tuple[str, dict[str, float]]] = []
        latencies: list[float] = []

        for q in queries:
            t0 = time.perf_counter()
            retrieved = strategy_fn(conn, q["query"], top_k)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            ideal = q["ideal_opinion_ids"]
            metrics = compute_all_metrics(retrieved, ideal)

            # Store per-query result
            conn.execute(
                """
                INSERT INTO benchmark_runs
                    (run_id, strategy, query_id, query_text, category,
                     retrieved_ids, latency_ms,
                     recall_at_5, recall_at_10, recall_at_20, mrr, ndcg_at_10)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id, strategy_name, q["id"], q["query"], q["category"],
                    json.dumps(retrieved), latency_ms,
                    metrics["recall_at_5"], metrics["recall_at_10"],
                    metrics["recall_at_20"], metrics["mrr"], metrics["ndcg_at_10"],
                ),
            )

            per_query_metrics.append(metrics)
            category_results.append((q["category"], metrics))
            latencies.append(latency_ms)

            status = "HIT" if metrics["mrr"] > 0 else "MISS"
            print(f"  [{status}] {q['id']:20s}  R@10={metrics['recall_at_10']:.2f}  "
                  f"MRR={metrics['mrr']:.3f}  lat={latency_ms:.0f}ms")

        # Aggregate: overall
        overall = aggregate_metrics(per_query_metrics)
        avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
        p95_lat = percentile(latencies, 95)

        conn.execute(
            """
            INSERT INTO benchmark_summary
                (run_id, strategy, category, num_queries,
                 recall_at_5, recall_at_10, recall_at_20, mrr, ndcg_at_10,
                 avg_latency_ms, p95_latency_ms, git_sha, query_set_version)
            VALUES (?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id, strategy_name, len(queries),
                overall["recall_at_5"], overall["recall_at_10"],
                overall["recall_at_20"], overall["mrr"], overall["ndcg_at_10"],
                avg_lat, p95_lat, git_sha, query_set_version,
            ),
        )

        # Aggregate: per category
        by_cat = aggregate_by_category(category_results)
        cat_latencies: dict[str, list[float]] = {}
        for q, lat in zip(queries, latencies):
            cat_latencies.setdefault(q["category"], []).append(lat)

        for cat, cat_metrics in sorted(by_cat.items()):
            cat_lats = cat_latencies.get(cat, [])
            conn.execute(
                """
                INSERT INTO benchmark_summary
                    (run_id, strategy, category, num_queries,
                     recall_at_5, recall_at_10, recall_at_20, mrr, ndcg_at_10,
                     avg_latency_ms, p95_latency_ms, git_sha, query_set_version)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id, strategy_name, cat, len(cat_lats),
                    cat_metrics["recall_at_5"], cat_metrics["recall_at_10"],
                    cat_metrics["recall_at_20"], cat_metrics["mrr"],
                    cat_metrics["ndcg_at_10"],
                    sum(cat_lats) / len(cat_lats) if cat_lats else 0.0,
                    percentile(cat_lats, 95),
                    git_sha, query_set_version,
                ),
            )

        conn.commit()

        # Print summary
        print(f"\n  {'OVERALL':20s}  R@5={overall['recall_at_5']:.3f}  "
              f"R@10={overall['recall_at_10']:.3f}  R@20={overall['recall_at_20']:.3f}  "
              f"MRR={overall['mrr']:.3f}  NDCG@10={overall['ndcg_at_10']:.3f}  "
              f"lat_avg={avg_lat:.0f}ms  lat_p95={p95_lat:.0f}ms")
        for cat in sorted(by_cat):
            m = by_cat[cat]
            print(f"  {cat:20s}  R@5={m['recall_at_5']:.3f}  "
                  f"R@10={m['recall_at_10']:.3f}  R@20={m['recall_at_20']:.3f}  "
                  f"MRR={m['mrr']:.3f}  NDCG@10={m['ndcg_at_10']:.3f}")
        print()

    # Compare to previous runs
    print_comparison(conn, strategy_names)

    conn.close()
    return run_id


def print_comparison(conn: sqlite3.Connection, strategies: list[str]):
    """Print last 5 runs for each strategy for quick comparison."""
    print(f"\n{'='*70}")
    print("  Historical comparison (last 5 runs, overall)")
    print(f"{'='*70}")

    for strategy in strategies:
        rows = conn.execute(
            """
            SELECT run_id, timestamp, recall_at_5, recall_at_10, recall_at_20,
                   mrr, ndcg_at_10, avg_latency_ms, num_queries
            FROM benchmark_summary
            WHERE strategy = ? AND category IS NULL
            ORDER BY timestamp DESC
            LIMIT 5
            """,
            (strategy,),
        ).fetchall()

        if not rows:
            continue

        print(f"\n  Strategy: {strategy}")
        print(f"  {'run_id':>12s}  {'timestamp':>19s}  {'R@5':>5s}  {'R@10':>5s}  "
              f"{'R@20':>5s}  {'MRR':>5s}  {'NDCG':>5s}  {'lat':>6s}  {'n':>3s}")
        print(f"  {'-'*80}")
        for r in rows:
            print(f"  {r[0]:>12s}  {r[1]:>19s}  {r[2]:.3f}  {r[3]:.3f}  "
                  f"{r[4]:.3f}  {r[5]:.3f}  {r[6]:.3f}  {r[7]:5.0f}ms  {r[8]:>3d}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run SCOTUS RAG benchmark")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="Path to scotus.db")
    parser.add_argument("--strategy", type=str, default=None,
                        help="Comma-separated strategy names (default: all)")
    parser.add_argument("--top-k", type=int, default=20, help="Number of results to retrieve")
    args = parser.parse_args()

    if args.strategy:
        names = [s.strip() for s in args.strategy.split(",")]
    else:
        names = list(STRATEGIES.keys())

    for name in names:
        if name not in STRATEGIES:
            parser.error(f"Unknown strategy: {name}. Available: {list(STRATEGIES.keys())}")

    run_benchmark(args.db, names, args.top_k)


if __name__ == "__main__":
    main()
