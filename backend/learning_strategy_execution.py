"""Offline execution of immutable PostgreSQL retrieval strategy manifests."""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any


_STOP_WORDS = {
    "это", "как", "что", "для", "или", "при", "над", "под", "его", "ее", "они",
    "the", "and", "for", "with", "from", "that", "this",
}


def _query_terms(query: str) -> set[str]:
    if not isinstance(query, str) or not query.strip() or len(query) > 1200:
        raise ValueError("benchmark query must contain 1 to 1200 characters")
    tokens = [
        token for token in re.findall(r"[a-zа-яё0-9]{3,}", query.casefold())
        if token not in _STOP_WORDS
    ]
    return set(dict.fromkeys(tokens[:32]))


def rank_lesson_candidates(
    query: str,
    rows: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
) -> list[int]:
    """Apply a validated declarative manifest to DB-retrieved lesson candidates."""
    terms = _query_terms(query)
    if not terms:
        return []
    parameters = manifest.get("parameters")
    if not isinstance(parameters, Mapping):
        raise ValueError("strategy manifest parameters are missing")

    coverage_weight = float(parameters["coverage_weight"])
    density_weight = float(parameters["density_weight"])
    full_text_weight = float(parameters["full_text_weight"])
    minimum_score = float(parameters["minimum_score"])
    result_limit = int(parameters["result_limit"])

    ranked: list[tuple[float, int]] = []
    for row in rows:
        lesson_id = row.get("id")
        if not isinstance(lesson_id, int) or isinstance(lesson_id, bool) or lesson_id <= 0:
            raise ValueError("retrieved lesson IDs must be positive integers")
        lesson_text = str(row.get("lesson") or "") + " " + str(row.get("evidence") or "")
        words = {
            token for token in re.findall(r"[a-zа-яё0-9]{3,}", lesson_text.casefold())
            if token not in _STOP_WORDS
        }
        overlap = terms & words
        if not overlap:
            continue
        coverage = len(overlap) / max(1, len(terms))
        density = len(overlap) / max(1, len(words))
        full_text_score = float(row.get("full_text_score") or 0.0)
        score = (
            coverage * coverage_weight
            + density * density_weight
            + min(full_text_weight, full_text_score * full_text_weight)
        )
        if score >= minimum_score:
            ranked.append((score, lesson_id))

    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [lesson_id for _, lesson_id in ranked[:result_limit]]


def retrieve_lesson_ids_for_strategy(conn, query: str, manifest: Mapping[str, Any]) -> list[int]:
    """Fetch bounded active lesson candidates, then apply a manifest's ranking policy."""
    terms = _query_terms(query)
    if not terms:
        return []
    parameters = manifest["parameters"]
    candidate_limit = int(parameters["candidate_limit"])
    tsquery = " | ".join(sorted(terms))
    rows = conn.execute(
        """
        SELECT id, lesson, evidence,
               ts_rank_cd(
                   to_tsvector('simple', lesson || ' ' || evidence),
                   to_tsquery('simple', %s)
               ) AS full_text_score
        FROM omnia_learning_lessons
        WHERE revoked_at IS NULL
          AND to_tsvector('simple', lesson || ' ' || evidence) @@ to_tsquery('simple', %s)
        ORDER BY full_text_score DESC, id DESC
        LIMIT %s
        """,
        (tsquery, tsquery, candidate_limit),
    ).fetchall()
    return rank_lesson_candidates(query, rows, manifest)


def execute_strategy_pair(
    conn,
    cases: Sequence[Mapping[str, Any]],
    baseline_manifest: Mapping[str, Any],
    candidate_manifest: Mapping[str, Any],
) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    """Run both registered strategies against the same live lesson snapshot."""
    baseline: dict[str, list[int]] = {}
    candidate: dict[str, list[int]] = {}
    for case in cases:
        query_id = case["query_id"]
        query = case["query"]
        baseline[query_id] = retrieve_lesson_ids_for_strategy(conn, query, baseline_manifest)
        candidate[query_id] = retrieve_lesson_ids_for_strategy(conn, query, candidate_manifest)
    return baseline, candidate
