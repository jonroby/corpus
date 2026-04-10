"""Retrieval quality metrics for the SCOTUS RAG evaluation harness."""

import math


def recall_at_k(retrieved: list[int], ideal: list[int], k: int) -> float:
    """Fraction of ideal results that appear in the top-k retrieved."""
    if not ideal:
        return 0.0
    top_k = set(retrieved[:k])
    hits = len(top_k & set(ideal))
    return hits / len(ideal)


def mrr(retrieved: list[int], ideal: list[int]) -> float:
    """Mean Reciprocal Rank: 1/rank of the first ideal result in retrieved list."""
    ideal_set = set(ideal)
    for i, rid in enumerate(retrieved):
        if rid in ideal_set:
            return 1.0 / (i + 1)
    return 0.0


def dcg_at_k(retrieved: list[int], ideal: list[int], k: int) -> float:
    """Discounted Cumulative Gain at k."""
    ideal_set = set(ideal)
    score = 0.0
    for i, rid in enumerate(retrieved[:k]):
        if rid in ideal_set:
            score += 1.0 / math.log2(i + 2)  # i+2 because log2(1)=0
    return score


def ndcg_at_k(retrieved: list[int], ideal: list[int], k: int) -> float:
    """Normalized DCG at k. Ideal DCG assumes all ideal docs appear in top positions."""
    if not ideal:
        return 0.0
    actual = dcg_at_k(retrieved, ideal, k)
    # Ideal DCG: all relevant docs ranked perfectly at top
    ideal_dcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(ideal), k)))
    if ideal_dcg == 0.0:
        return 0.0
    return actual / ideal_dcg


def compute_all_metrics(
    retrieved: list[int], ideal: list[int]
) -> dict[str, float]:
    """Compute all metrics for a single query."""
    return {
        "recall_at_5": recall_at_k(retrieved, ideal, 5),
        "recall_at_10": recall_at_k(retrieved, ideal, 10),
        "recall_at_20": recall_at_k(retrieved, ideal, 20),
        "mrr": mrr(retrieved, ideal),
        "ndcg_at_10": ndcg_at_k(retrieved, ideal, 10),
    }


def aggregate_metrics(
    per_query: list[dict[str, float]],
) -> dict[str, float]:
    """Average metrics across all queries."""
    if not per_query:
        return {}
    keys = per_query[0].keys()
    return {k: sum(q[k] for q in per_query) / len(per_query) for k in keys}


def aggregate_by_category(
    results: list[tuple[str, dict[str, float]]],
) -> dict[str, dict[str, float]]:
    """Group (category, metrics) pairs and average within each category."""
    from collections import defaultdict

    groups: dict[str, list[dict[str, float]]] = defaultdict(list)
    for category, metrics in results:
        groups[category].append(metrics)
    return {cat: aggregate_metrics(ms) for cat, ms in groups.items()}
