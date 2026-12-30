"""Deterministic offline metrics for evaluating OMNIA retrieval rankings.

This module deliberately does not activate learning policies or mutate runtime
configuration. It only measures a supplied ranking against curator-labelled IDs.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import TypedDict


class RankingMetrics(TypedDict):
    k: int
    relevant_count: int
    retrieved_count: int
    hits_at_k: int
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float


def _validated_ids(values: Iterable[int], *, field: str) -> list[int]:
    result: list[int] = []
    for value in values:
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{field} must contain positive integer IDs")
        result.append(value)
    return result


def evaluate_ranking(
    relevant_ids: Iterable[int],
    retrieved_ids: Sequence[int],
    *,
    k: int = 10,
) -> RankingMetrics:
    """Return deterministic binary-relevance metrics for one retrieval query.

    Duplicate retrieved IDs are ignored after their first occurrence. Precision
    uses k as its denominator (so returning fewer than k items is penalized).
    An empty relevance set is valid and produces zero recall/NDCG.
    """
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer")
    relevant_list = _validated_ids(relevant_ids, field="relevant_ids")
    ranked_list = _validated_ids(retrieved_ids, field="retrieved_ids")
    relevant = set(relevant_list)
    ranked: list[int] = []
    seen: set[int] = set()
    for item_id in ranked_list:
        if item_id not in seen:
            ranked.append(item_id)
            seen.add(item_id)

    top = ranked[:k]
    hits = sum(1 for item_id in top if item_id in relevant)
    first_relevant_rank = next(
        (rank for rank, item_id in enumerate(ranked, start=1) if item_id in relevant),
        None,
    )
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, item_id in enumerate(top, start=1)
        if item_id in relevant
    )
    ideal_hits = min(len(relevant), k)
    ideal_dcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))

    return {
        "k": k,
        "relevant_count": len(relevant),
        "retrieved_count": len(ranked),
        "hits_at_k": hits,
        "precision_at_k": hits / k,
        "recall_at_k": hits / len(relevant) if relevant else 0.0,
        "reciprocal_rank": 1.0 / first_relevant_rank if first_relevant_rank else 0.0,
        "ndcg_at_k": dcg / ideal_dcg if ideal_dcg else 0.0,
    }
