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
    try:
        iterator = iter(values)
    except TypeError as exc:
        raise ValueError(f"{field} must be an iterable of positive integer IDs") from exc
    for value in iterator:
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


def evaluate_ranking_suite(
    cases: Sequence[dict[str, object]],
    *,
    k: int = 10,
) -> dict[str, object]:
    """Evaluate a labelled retrieval suite and return macro-averaged metrics.

    Each case contains a unique non-empty query_id, relevant_ids, and
    retrieved_ids. Query IDs and result order are preserved in the report.
    """
    if not isinstance(cases, Sequence) or isinstance(cases, (str, bytes)) or not cases:
        raise ValueError("cases must be a non-empty sequence")
    if len(cases) > 10000:
        raise ValueError("cases exceeds the maximum benchmark suite size (10000)")
    reports: dict[str, RankingMetrics] = {}
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("each case must be a dictionary")
        query_id = case.get("query_id")
        if not isinstance(query_id, str) or not query_id.strip():
            raise ValueError("query_id must be a non-empty string")
        query_id = query_id.strip()
        if query_id in reports:
            raise ValueError("query_id values must be unique")
        if "relevant_ids" not in case or "retrieved_ids" not in case:
            raise ValueError("each case must include relevant_ids and retrieved_ids")
        reports[query_id] = evaluate_ranking(
            case["relevant_ids"], case["retrieved_ids"], k=k
        )
    metric_names = (
        "precision_at_k",
        "recall_at_k",
        "reciprocal_rank",
        "ndcg_at_k",
    )
    macro = {
        name: sum(float(report[name]) for report in reports.values()) / len(reports)
        for name in metric_names
    }
    return {
        "query_count": len(reports),
        "k": k,
        "macro_metrics": macro,
        "per_query": reports,
    }


def compare_ranking_suites(
    baseline_cases: Sequence[dict[str, object]],
    candidate_cases: Sequence[dict[str, object]],
    *,
    k: int = 10,
    min_mean_ndcg_improvement: float = 0.0,
    max_query_ndcg_regression: float = 0.0,
    max_query_recall_regression: float = 0.0,
) -> dict[str, object]:
    """Compare paired retrieval suites without activating the candidate.

    Both suites must contain exactly the same query IDs and relevance labels.
    Acceptance is a deterministic evaluation gate only; it never changes
    runtime routing, memory, or learning state.
    """
    thresholds = {
        "min_mean_ndcg_improvement": min_mean_ndcg_improvement,
        "max_query_ndcg_regression": max_query_ndcg_regression,
        "max_query_recall_regression": max_query_recall_regression,
    }
    for name, value in thresholds.items():
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"{name} must be a finite non-negative number")

    baseline = evaluate_ranking_suite(baseline_cases, k=k)
    candidate = evaluate_ranking_suite(candidate_cases, k=k)
    baseline_rows = baseline["per_query"]
    candidate_rows = candidate["per_query"]
    if set(baseline_rows) != set(candidate_rows):
        raise ValueError("baseline and candidate must contain identical query IDs")

    candidate_by_id = {
        item["query_id"].strip(): item for item in candidate_cases
    }
    for case in baseline_cases:
        query_id = case["query_id"].strip()
        matching = candidate_by_id[query_id]
        if set(_validated_ids(case["relevant_ids"], field="relevant_ids")) != set(
            _validated_ids(matching["relevant_ids"], field="relevant_ids")
        ):
            raise ValueError("baseline and candidate relevance labels must match")

    per_query_delta: dict[str, dict[str, float]] = {}
    for query_id in baseline_rows:
        before = baseline_rows[query_id]
        after = candidate_rows[query_id]
        per_query_delta[query_id] = {
            "ndcg_at_k": float(after["ndcg_at_k"]) - float(before["ndcg_at_k"]),
            "recall_at_k": float(after["recall_at_k"]) - float(before["recall_at_k"]),
        }

    mean_ndcg_delta = (
        float(candidate["macro_metrics"]["ndcg_at_k"])
        - float(baseline["macro_metrics"]["ndcg_at_k"])
    )
    worst_ndcg_delta = min(delta["ndcg_at_k"] for delta in per_query_delta.values())
    worst_recall_delta = min(delta["recall_at_k"] for delta in per_query_delta.values())
    accepted = (
        mean_ndcg_delta >= min_mean_ndcg_improvement
        and worst_ndcg_delta >= -max_query_ndcg_regression
        and worst_recall_delta >= -max_query_recall_regression
    )
    return {
        "k": k,
        "baseline": baseline,
        "candidate": candidate,
        "mean_ndcg_delta": mean_ndcg_delta,
        "worst_query_ndcg_delta": worst_ndcg_delta,
        "worst_query_recall_delta": worst_recall_delta,
        "per_query_delta": per_query_delta,
        "candidate_passes_evaluation_gate": accepted,
        "activation": "not_performed_creator_approval_and_separate_release_required",
    }
