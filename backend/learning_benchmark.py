"""Deterministic offline metrics for evaluating OMNIA retrieval rankings.

This module deliberately does not activate learning policies or mutate runtime
configuration. It only measures a supplied ranking against curator-labelled IDs.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import TypedDict


MAX_POSTGRES_BIGINT = 9_223_372_036_854_775_807
MAX_BENCHMARK_QUERIES = 1000
MAX_IDS_PER_QUERY = 10_000
MAX_IDS_PER_RANKING_MAP = 100_000
MAX_IDS_PER_SUITE = 100_000


class RankingMetrics(TypedDict):
    k: int
    relevant_count: int
    retrieved_count: int
    hits_at_k: int
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float


def _validated_ids(
    values: Iterable[int], *, field: str, max_count: int = 100_000
) -> list[int]:
    if isinstance(values, (str, bytes, Mapping)):
        raise ValueError(f"{field} must be an iterable of positive integer IDs")
    try:
        iterator = iter(values)
    except TypeError as exc:
        raise ValueError(f"{field} must be an iterable of positive integer IDs") from exc

    result: list[int] = []
    for value in iterator:
        if len(result) >= max_count:
            raise ValueError(f"{field} exceeds the maximum benchmark ID count ({max_count})")
        if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= MAX_POSTGRES_BIGINT:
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
    if not isinstance(retrieved_ids, Sequence) or isinstance(retrieved_ids, (str, bytes)):
        raise ValueError("retrieved_ids must be an ordered sequence of positive integer IDs")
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


def compare_ranking_sets(
    relevant_by_query: "Mapping[str, Iterable[int]]",
    baseline_by_query: "Mapping[str, Sequence[int]]",
    candidate_by_query: "Mapping[str, Sequence[int]]",
    *,
    k: int = 10,
    max_regression: float = 0.0,
) -> dict[str, object]:
    """Compare two retrieval strategies on the same labelled query set.

    Metrics are macro-averaged across queries. The candidate passes only when
    no per-query metric regresses by more than the configured tolerance.
    Query IDs are processed in sorted order so output is reproducible.
    """
    if not isinstance(relevant_by_query, Mapping) or not isinstance(
        baseline_by_query, Mapping
    ) or not isinstance(candidate_by_query, Mapping):
        raise ValueError("query rankings must be mappings")
    query_ids = set(relevant_by_query)
    if (
        not query_ids
        or len(query_ids) > MAX_BENCHMARK_QUERIES
        or query_ids != set(baseline_by_query)
        or query_ids != set(candidate_by_query)
    ):
        raise ValueError(
            f"all strategies must contain the same non-empty query set of at most {MAX_BENCHMARK_QUERIES} queries"
        )
    if any(not isinstance(query_id, str) or not query_id.strip() for query_id in query_ids):
        raise ValueError("query IDs must be non-empty strings")

    bounded_rankings: dict[str, dict[str, list[int]]] = {}
    for field, source in (
        ("relevant_ids", relevant_by_query),
        ("baseline_ids", baseline_by_query),
        ("candidate_ids", candidate_by_query),
    ):
        normalized: dict[str, list[int]] = {}
        total_ids = 0
        for query_id in sorted(query_ids):
            if field != "relevant_ids" and (
                not isinstance(source[query_id], Sequence)
                or isinstance(source[query_id], (str, bytes))
            ):
                raise ValueError(f"{field} must be an ordered sequence of positive integer IDs")
            ids = _validated_ids(
                source[query_id], field=field, max_count=MAX_IDS_PER_QUERY
            )
            total_ids += len(ids)
            if total_ids > MAX_IDS_PER_RANKING_MAP:
                raise ValueError(
                    f"{field} exceeds the maximum aggregate benchmark ID count ({MAX_IDS_PER_RANKING_MAP})"
                )
            normalized[query_id] = ids
        bounded_rankings[field] = normalized
    if not isinstance(max_regression, (int, float)) or isinstance(max_regression, bool):
        raise ValueError("max_regression must be a finite number from 0 to 1")
    try:
        regression_tolerance = float(max_regression)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("max_regression must be a finite number from 0 to 1") from exc
    if not math.isfinite(regression_tolerance) or not 0 <= regression_tolerance <= 1:
        raise ValueError("max_regression must be a finite number from 0 to 1")

    metric_names = (
        "precision_at_k",
        "recall_at_k",
        "reciprocal_rank",
        "ndcg_at_k",
    )
    per_query: dict[str, dict[str, RankingMetrics]] = {}
    for query_id in sorted(query_ids):
        relevant_ids = bounded_rankings["relevant_ids"][query_id]
        per_query[query_id] = {
            "baseline": evaluate_ranking(relevant_ids, bounded_rankings["baseline_ids"][query_id], k=k),
            "candidate": evaluate_ranking(relevant_ids, bounded_rankings["candidate_ids"][query_id], k=k),
        }

    query_count = len(query_ids)
    baseline_macro = {
        name: sum(per_query[q]["baseline"][name] for q in sorted(query_ids))
        / query_count
        for name in metric_names
    }
    candidate_macro = {
        name: sum(per_query[q]["candidate"][name] for q in sorted(query_ids))
        / query_count
        for name in metric_names
    }
    deltas = {
        name: candidate_macro[name] - baseline_macro[name] for name in metric_names
    }
    regressed_queries = [
        query_id
        for query_id in sorted(query_ids)
        if any(
            per_query[query_id]["candidate"][name]
            - per_query[query_id]["baseline"][name]
            < -regression_tolerance
            for name in metric_names
        )
    ]
    return {
        "query_count": query_count,
        "k": k,
        "max_regression": regression_tolerance,
        "baseline": baseline_macro,
        "candidate": candidate_macro,
        "deltas": deltas,
        "regressed_queries": regressed_queries,
        "passed": not regressed_queries,
        "per_query": per_query,
    }


def evaluate_ranking_suite(
    cases: Sequence[dict[str, object]],
    *,
    k: int = 10,
) -> dict[str, object]:
    """Evaluate a bounded labelled retrieval suite with macro and per-query metrics."""
    if not isinstance(cases, Sequence) or isinstance(cases, (str, bytes)) or not cases:
        raise ValueError("cases must be a non-empty sequence")
    if len(cases) > 10000:
        raise ValueError("cases exceeds the maximum benchmark suite size (10000)")
    reports: dict[str, RankingMetrics] = {}
    total_relevant_ids = 0
    total_retrieved_ids = 0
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
        relevant_ids = _validated_ids(
            case["relevant_ids"], field="relevant_ids", max_count=MAX_IDS_PER_QUERY
        )
        if not isinstance(case["retrieved_ids"], Sequence) or isinstance(case["retrieved_ids"], (str, bytes)):
            raise ValueError("retrieved_ids must be an ordered sequence of positive integer IDs")
        retrieved_ids = _validated_ids(
            case["retrieved_ids"], field="retrieved_ids", max_count=MAX_IDS_PER_QUERY
        )
        total_relevant_ids += len(relevant_ids)
        total_retrieved_ids += len(retrieved_ids)
        if total_relevant_ids > MAX_IDS_PER_SUITE:
            raise ValueError("suite relevant_ids exceeds the maximum aggregate benchmark ID count")
        if total_retrieved_ids > MAX_IDS_PER_SUITE:
            raise ValueError("suite retrieved_ids exceeds the maximum aggregate benchmark ID count")
        reports[query_id] = evaluate_ranking(relevant_ids, retrieved_ids, k=k)
    metric_names = (
        "precision_at_k",
        "recall_at_k",
        "reciprocal_rank",
        "ndcg_at_k",
    )
    macro = {
        name: math.fsum(float(report[name]) for report in reports.values()) / len(reports)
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
    """Compare paired retrieval suites; passing the gate never activates a candidate."""
    thresholds = {
        "min_mean_ndcg_improvement": min_mean_ndcg_improvement,
        "max_query_ndcg_regression": max_query_ndcg_regression,
        "max_query_recall_regression": max_query_recall_regression,
    }
    normalized_thresholds: dict[str, float] = {}
    for name, value in thresholds.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f"{name} must be a finite non-negative number")
        try:
            normalized = float(value)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a finite non-negative number") from exc
        if not math.isfinite(normalized) or normalized < 0:
            raise ValueError(f"{name} must be a finite non-negative number")
        normalized_thresholds[name] = normalized

    def normalize_cases(
        cases: Sequence[dict[str, object]],
    ) -> list[dict[str, object]]:
        if not isinstance(cases, Sequence) or isinstance(cases, (str, bytes)) or not cases:
            raise ValueError("cases must be a non-empty sequence")
        if len(cases) > 10000:
            raise ValueError("cases exceeds the maximum benchmark suite size (10000)")
        normalized: list[dict[str, object]] = []
        total_relevant_ids = 0
        total_retrieved_ids = 0
        for case in cases:
            if not isinstance(case, dict):
                raise ValueError("each case must be a dictionary")
            if "relevant_ids" not in case or "retrieved_ids" not in case:
                raise ValueError("each case must include relevant_ids and retrieved_ids")
            relevant_ids = _validated_ids(
                case["relevant_ids"], field="relevant_ids", max_count=MAX_IDS_PER_QUERY
            )
            if not isinstance(case["retrieved_ids"], Sequence) or isinstance(case["retrieved_ids"], (str, bytes)):
                raise ValueError("retrieved_ids must be an ordered sequence of positive integer IDs")
            retrieved_ids = _validated_ids(
                case["retrieved_ids"], field="retrieved_ids", max_count=MAX_IDS_PER_QUERY
            )
            total_relevant_ids += len(relevant_ids)
            total_retrieved_ids += len(retrieved_ids)
            if total_relevant_ids > MAX_IDS_PER_SUITE:
                raise ValueError("suite relevant_ids exceeds the maximum aggregate benchmark ID count")
            if total_retrieved_ids > MAX_IDS_PER_SUITE:
                raise ValueError("suite retrieved_ids exceeds the maximum aggregate benchmark ID count")
            normalized.append({
                **case,
                "relevant_ids": relevant_ids,
                "retrieved_ids": retrieved_ids,
            })
        return normalized

    normalized_baseline = normalize_cases(baseline_cases)
    normalized_candidate = normalize_cases(candidate_cases)
    baseline = evaluate_ranking_suite(normalized_baseline, k=k)
    candidate = evaluate_ranking_suite(normalized_candidate, k=k)
    baseline_rows = baseline["per_query"]
    candidate_rows = candidate["per_query"]
    if set(baseline_rows) != set(candidate_rows):
        raise ValueError("baseline and candidate must contain identical query IDs")

    candidate_by_id = {item["query_id"].strip(): item for item in normalized_candidate}
    for case in normalized_baseline:
        query_id = case["query_id"].strip()
        matching = candidate_by_id[query_id]
        if set(case["relevant_ids"]) != set(matching["relevant_ids"]):
            raise ValueError("baseline and candidate relevance labels must match")

    per_query_delta: dict[str, dict[str, float]] = {}
    for query_id in sorted(baseline_rows):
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
        mean_ndcg_delta >= normalized_thresholds["min_mean_ndcg_improvement"]
        and worst_ndcg_delta >= -normalized_thresholds["max_query_ndcg_regression"]
        and worst_recall_delta >= -normalized_thresholds["max_query_recall_regression"]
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
