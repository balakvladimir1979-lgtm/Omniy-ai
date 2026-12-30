"""Immutable, declarative retrieval-strategy manifests.

Manifests describe candidate ranking settings for audit and benchmark identity.
They are metadata only: this module never executes code or changes live retrieval.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from typing import TypedDict


_VERSION_PATTERN = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?$")


class StrategyParameters(TypedDict):
    candidate_limit: int
    result_limit: int
    coverage_weight: float
    density_weight: float
    full_text_weight: float
    minimum_score: float


class LearningStrategyManifest(TypedDict):
    schema_version: int
    strategy_id: str
    version: str
    description: str
    retrieval_mode: str
    parameters: StrategyParameters
    fingerprint: str


def _bounded_number(value: object, field: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{field} must be a finite number from 0 to 1")
    try:
        numeric = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a finite number from 0 to 1") from exc
    if not math.isfinite(numeric) or not 0 <= numeric <= 1:
        raise ValueError(f"{field} must be a finite number from 0 to 1")
    return numeric


def load_learning_strategy_manifest(payload: object) -> LearningStrategyManifest:
    """Validate and content-address a versioned, non-executable strategy manifest."""
    if not isinstance(payload, Mapping):
        raise ValueError("strategy manifest must be a JSON object")
    expected = {
        "schema_version", "strategy_id", "version", "description",
        "retrieval_mode", "parameters",
    }
    if set(payload) != expected:
        raise ValueError("strategy manifest must contain exactly the supported fields")

    schema_version = payload["schema_version"]
    if (
        not isinstance(schema_version, int)
        or isinstance(schema_version, bool)
        or schema_version != 1
    ):
        raise ValueError("unsupported strategy manifest schema_version")

    strategy_id = payload["strategy_id"]
    if not isinstance(strategy_id, str) or not strategy_id.strip() or len(strategy_id) > 120:
        raise ValueError("strategy_id must be a non-empty string of at most 120 characters")
    strategy_id = strategy_id.strip()

    version = payload["version"]
    if not isinstance(version, str) or len(version) > 120 or version != version.strip() or not _VERSION_PATTERN.fullmatch(version):
        raise ValueError("version must use semantic version form MAJOR.MINOR.PATCH")
    version = version

    description = payload["description"]
    if not isinstance(description, str) or not description.strip() or len(description) > 500:
        raise ValueError("description must contain 1 to 500 characters")
    description = description.strip()

    retrieval_mode = payload["retrieval_mode"]
    if retrieval_mode != "postgres_fts":
        raise ValueError("retrieval_mode must be postgres_fts")

    raw_parameters = payload["parameters"]
    parameter_fields = {
        "candidate_limit", "result_limit", "coverage_weight",
        "density_weight", "full_text_weight", "minimum_score",
    }
    if not isinstance(raw_parameters, Mapping) or set(raw_parameters) != parameter_fields:
        raise ValueError("parameters must contain exactly the supported ranking settings")

    candidate_limit = raw_parameters["candidate_limit"]
    if (
        not isinstance(candidate_limit, int)
        or isinstance(candidate_limit, bool)
        or not 1 <= candidate_limit <= 300
    ):
        raise ValueError("candidate_limit must be an integer from 1 to 300")

    result_limit = raw_parameters["result_limit"]
    if (
        not isinstance(result_limit, int)
        or isinstance(result_limit, bool)
        or not 1 <= result_limit <= 12
    ):
        raise ValueError("result_limit must be an integer from 1 to 12")

    weights = {
        name: _bounded_number(raw_parameters[name], name)
        for name in ("coverage_weight", "density_weight", "full_text_weight")
    }
    weight_total = math.fsum(weights.values())
    if not math.isclose(weight_total, 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("ranking weights must sum to 1")
    # Tolerated decimal/binary rounding drift must not alter the intended
    # normalized weighting scale or produce unstable strategy fingerprints.
    weights = {name: weight / weight_total for name, weight in weights.items()}

    parameters: StrategyParameters = {
        "candidate_limit": candidate_limit,
        "result_limit": result_limit,
        **weights,
        "minimum_score": _bounded_number(raw_parameters["minimum_score"], "minimum_score"),
    }
    normalized = {
        "schema_version": 1,
        "strategy_id": strategy_id,
        "version": version,
        "description": description,
        "retrieval_mode": retrieval_mode,
        "parameters": parameters,
    }
    canonical = json.dumps(
        normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return {
        **normalized,
        "fingerprint": hashlib.sha256(canonical).hexdigest(),
    }
