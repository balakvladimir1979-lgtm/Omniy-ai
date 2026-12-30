"""Validated, content-addressed datasets for offline retrieval benchmarks.

Dataset loading is deliberately separate from runtime learning. The loader
accepts curator-labelled cases, validates provenance and IDs, and computes a
stable SHA-256 fingerprint so benchmark results can identify their exact input.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import TypedDict


MAX_DATASET_CASES = 1000
MAX_QUERY_LENGTH = 1200
MAX_RELEVANT_IDS_PER_CASE = 10_000
MAX_TOTAL_RELEVANT_IDS = 100_000
MAX_POSTGRES_BIGINT = 9_223_372_036_854_775_807


class BenchmarkCase(TypedDict):
    query_id: str
    query: str
    relevant_ids: list[int]
    annotation_basis: str


class BenchmarkDataset(TypedDict):
    schema_version: int
    dataset_id: str
    cases: list[BenchmarkCase]
    fingerprint: str


def load_benchmark_dataset(payload: object) -> BenchmarkDataset:
    """Validate a labelled dataset and return it with a stable content hash.

    The fingerprint covers schema version, dataset ID, and all case content.
    Mapping key order and irrelevant JSON whitespace do not affect the hash.
    """
    if not isinstance(payload, Mapping):
        raise ValueError("dataset must be a JSON object")
    if set(payload) != {"schema_version", "dataset_id", "cases"}:
        raise ValueError("dataset must contain exactly schema_version, dataset_id, and cases")

    schema_version = payload["schema_version"]
    if not isinstance(schema_version, int) or isinstance(schema_version, bool) or schema_version != 1:
        raise ValueError("unsupported benchmark dataset schema_version")

    dataset_id = payload["dataset_id"]
    if not isinstance(dataset_id, str) or not dataset_id.strip() or len(dataset_id) > 120:
        raise ValueError("dataset_id must be a non-empty string of at most 120 characters")

    raw_cases = payload["cases"]
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("cases must be a non-empty list")
    if len(raw_cases) > MAX_DATASET_CASES:
        raise ValueError(f"dataset cannot contain more than {MAX_DATASET_CASES} cases")

    cases: list[BenchmarkCase] = []
    seen_query_ids: set[str] = set()
    total_relevant_ids = 0
    for index, raw_case in enumerate(raw_cases):
        if not isinstance(raw_case, Mapping) or set(raw_case) != {
            "query_id", "query", "relevant_ids", "annotation_basis"
        }:
            raise ValueError(f"case {index} must contain exactly query_id, query, relevant_ids, and annotation_basis")

        query_id = raw_case["query_id"]
        if not isinstance(query_id, str) or not query_id.strip() or len(query_id) > 120:
            raise ValueError(f"case {index} query_id must be a non-empty string of at most 120 characters")
        query_id = query_id.strip()
        if query_id in seen_query_ids:
            raise ValueError(f"duplicate query_id after normalization: {query_id}")
        seen_query_ids.add(query_id)

        query = raw_case["query"]
        if not isinstance(query, str) or not query.strip() or len(query) > MAX_QUERY_LENGTH:
            raise ValueError(f"case {query_id} query must contain 1 to {MAX_QUERY_LENGTH} characters")

        raw_relevant_ids = raw_case["relevant_ids"]
        if not isinstance(raw_relevant_ids, list) or not raw_relevant_ids:
            raise ValueError(f"case {query_id} relevant_ids must be a non-empty list")
        if len(raw_relevant_ids) > MAX_RELEVANT_IDS_PER_CASE:
            raise ValueError(
                f"case {query_id} cannot contain more than {MAX_RELEVANT_IDS_PER_CASE} relevant IDs"
            )
        total_relevant_ids += len(raw_relevant_ids)
        if total_relevant_ids > MAX_TOTAL_RELEVANT_IDS:
            raise ValueError(
                f"dataset cannot contain more than {MAX_TOTAL_RELEVANT_IDS} relevant IDs in total"
            )
        relevant_ids: list[int] = []
        seen_relevant_ids: set[int] = set()
        for relevant_id in raw_relevant_ids:
            if not isinstance(relevant_id, int) or isinstance(relevant_id, bool) or not 1 <= relevant_id <= MAX_POSTGRES_BIGINT:
                raise ValueError(f"case {query_id} relevant_ids must contain positive integer IDs")
            if relevant_id in seen_relevant_ids:
                raise ValueError(f"case {query_id} contains duplicate relevant IDs")
            seen_relevant_ids.add(relevant_id)
            relevant_ids.append(relevant_id)

        annotation_basis = raw_case["annotation_basis"]
        if (
            not isinstance(annotation_basis, str)
            or not annotation_basis.strip()
            or len(annotation_basis) > 1000
        ):
            raise ValueError(f"case {query_id} requires a concise annotation_basis")

        cases.append({
            "query_id": query_id.strip(),
            "query": query.strip(),
            "relevant_ids": sorted(relevant_ids),
            "annotation_basis": annotation_basis.strip(),
        })

    normalized = {
        "schema_version": schema_version,
        "dataset_id": dataset_id.strip(),
        "cases": sorted(cases, key=lambda case: case["query_id"]),
    }
    canonical = json.dumps(
        normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return {
        **normalized,
        "fingerprint": hashlib.sha256(canonical).hexdigest(),
    }
