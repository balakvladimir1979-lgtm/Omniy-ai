"""Deterministic, model-agnostic capability benchmark comparisons.

The evaluator scores supplied predictions against curator-labelled cases. It
never calls a model, changes runtime behavior, or treats a benchmark score as
proof of general intelligence.
"""
from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any


MAX_CASES = 2000
MAX_CAPABILITIES = 50
MAX_ID_LENGTH = 120
MAX_CASE_VALUE_CHARS = 10_000
MAX_DATASET_CHARS = 2_000_000
SUPPORTED_EVALUATORS = {"exact_match", "normalized_text", "numeric_tolerance"}


def _canonical(value: Any) -> str:
    try:
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("benchmark values must be finite JSON-compatible values") from exc


def _normalized_text(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("normalized_text evaluator requires string values")
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _finite_number(value: Any, field: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{field} must be a finite number")
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite number")
    return number


def _validate_cases(cases: object) -> tuple[list[dict[str, Any]], str]:
    if not isinstance(cases, Sequence) or isinstance(cases, (str, bytes)) or not cases:
        raise ValueError("cases must be a non-empty sequence")
    if len(cases) > MAX_CASES:
        raise ValueError(f"cases cannot exceed {MAX_CASES} items")
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    capabilities: set[str] = set()
    for index, raw in enumerate(cases):
        if not isinstance(raw, Mapping):
            raise ValueError(f"case {index} must be an object")
        evaluator = raw.get("evaluator")
        required = {"case_id", "capability", "evaluator", "expected"}
        allowed = required | {"tolerance"}
        if set(raw) - allowed or not required.issubset(raw):
            raise ValueError(f"case {index} must contain case_id, capability, evaluator, expected and optional tolerance")
        case_id = raw["case_id"]
        capability = raw["capability"]
        if not isinstance(case_id, str) or not case_id.strip() or len(case_id) > MAX_ID_LENGTH:
            raise ValueError(f"case {index} has an invalid case_id")
        case_id = case_id.strip()
        if case_id in seen:
            raise ValueError(f"duplicate case_id: {case_id}")
        seen.add(case_id)
        if not isinstance(capability, str) or not capability.strip() or len(capability) > MAX_ID_LENGTH:
            raise ValueError(f"case {case_id} has an invalid capability")
        capability = capability.strip()
        capabilities.add(capability)
        if not isinstance(evaluator, str) or evaluator not in SUPPORTED_EVALUATORS:
            raise ValueError(f"case {case_id} uses an unsupported evaluator")
        expected = raw["expected"]
        item: dict[str, Any] = {
            "case_id": case_id,
            "capability": capability,
            "evaluator": evaluator,
            "expected": expected,
        }
        encoded_expected = _canonical(expected)
        if len(encoded_expected) > MAX_CASE_VALUE_CHARS:
            raise ValueError(f"case {case_id}.expected exceeds the maximum serialized value size")
        if evaluator == "normalized_text":
            _normalized_text(expected)
        if evaluator == "numeric_tolerance":
            _finite_number(expected, f"{case_id}.expected")
            tolerance = _finite_number(raw.get("tolerance", 0.0), f"{case_id}.tolerance")
            if tolerance < 0:
                raise ValueError(f"{case_id}.tolerance cannot be negative")
            item["tolerance"] = tolerance
        elif "tolerance" in raw:
            raise ValueError(f"{case_id}.tolerance is only valid for numeric_tolerance")
        normalized.append(item)
    if len(capabilities) > MAX_CAPABILITIES:
        raise ValueError(f"benchmark cannot exceed {MAX_CAPABILITIES} capabilities")
    normalized.sort(key=lambda item: item["case_id"])
    encoded_dataset = _canonical(normalized)
    if len(encoded_dataset.encode("utf-8")) > MAX_DATASET_CHARS:
        raise ValueError("benchmark dataset exceeds the maximum serialized size")
    fingerprint = hashlib.sha256(encoded_dataset.encode("utf-8")).hexdigest()
    return normalized, fingerprint


def _matches(case: Mapping[str, Any], prediction: Any) -> bool:
    evaluator = case["evaluator"]
    expected = case["expected"]
    if evaluator == "numeric_tolerance":
        actual = _finite_number(prediction, f"{case['case_id']}.prediction")
        target = _finite_number(expected, f"{case['case_id']}.expected")
        return abs(actual - target) <= case["tolerance"]
    if evaluator == "normalized_text":
        if not isinstance(prediction, str) or len(prediction) > MAX_CASE_VALUE_CHARS:
            raise ValueError("normalized_text prediction must be a bounded string")
        return _normalized_text(prediction) == _normalized_text(expected)
    encoded_prediction = _canonical(prediction)
    if len(encoded_prediction) > MAX_CASE_VALUE_CHARS:
        raise ValueError("prediction exceeds the maximum serialized value size")
    if evaluator == "exact_match":
        return encoded_prediction == _canonical(expected)
    raise ValueError("unsupported evaluator")


def _score(cases: list[dict[str, Any]], predictions: Mapping[str, Any], label: str) -> dict[str, Any]:
    expected_ids = {case["case_id"] for case in cases}
    if not isinstance(predictions, Mapping) or set(predictions) != expected_ids:
        raise ValueError(f"{label} predictions must contain exactly the benchmark case IDs")
    grouped: dict[str, list[bool]] = defaultdict(list)
    failed: dict[str, list[str]] = defaultdict(list)
    for case in cases:
        try:
            passed = _matches(case, predictions[case["case_id"]])
        except ValueError as exc:
            raise ValueError(f"{label} prediction for {case['case_id']}: {exc}") from exc
        grouped[case["capability"]].append(passed)
        if not passed:
            failed[case["capability"]].append(case["case_id"])
    per_capability = {
        name: {
            "case_count": len(results),
            "passed_count": sum(results),
            "score": sum(results) / len(results),
            "failed_case_ids": failed[name],
        }
        for name, results in sorted(grouped.items())
    }
    macro_score = sum(item["score"] for item in per_capability.values()) / len(per_capability)
    return {
        "macro_score": macro_score,
        "case_count": len(cases),
        "passed_count": sum(item["passed_count"] for item in per_capability.values()),
        "per_capability": per_capability,
    }


def compare_capability_predictions(
    cases: Sequence[Mapping[str, Any]],
    baseline_predictions: Mapping[str, Any],
    candidate_predictions: Mapping[str, Any],
    *,
    max_regression: float = 0.0,
) -> dict[str, Any]:
    """Compare candidate predictions with a baseline on identical labelled cases.

    Each capability receives equal weight in the macro score. A candidate
    passes only if no capability regresses beyond max_regression. This is a
    narrow, deterministic benchmark; it does not establish broad model ranking.
    """
    tolerance = _finite_number(max_regression, "max_regression")
    if not 0 <= tolerance <= 1:
        raise ValueError("max_regression must be between 0 and 1")
    validated, fingerprint = _validate_cases(cases)
    baseline = _score(validated, baseline_predictions, "baseline")
    candidate = _score(validated, candidate_predictions, "candidate")
    deltas = {
        name: candidate["per_capability"][name]["score"] - baseline["per_capability"][name]["score"]
        for name in baseline["per_capability"]
    }
    regressed = sorted(name for name, delta in deltas.items() if delta < -tolerance)
    return {
        "dataset_fingerprint": fingerprint,
        "case_count": len(validated),
        "capability_count": len(deltas),
        "max_regression": tolerance,
        "baseline": baseline,
        "candidate": candidate,
        "capability_deltas": deltas,
        "regressed_capabilities": regressed,
        "passed": not regressed,
        "interpretation": (
            "Candidate did not regress beyond the configured tolerance on this dataset. "
            "This result is limited to the included cases and evaluators."
            if not regressed else
            "Candidate regressed on one or more capabilities. Do not promote based on this benchmark."
        ),
    }
