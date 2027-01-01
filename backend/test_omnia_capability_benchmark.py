from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from omnia_capability_benchmark import compare_capability_predictions


def test_capability_benchmark_scores_multiple_evaluator_types():
    cases = [
        {"case_id": "logic-1", "capability": "logic", "evaluator": "exact_match", "expected": {"answer": 42}},
        {"case_id": "language-1", "capability": "language", "evaluator": "normalized_text", "expected": "Привет, мир"},
        {"case_id": "math-1", "capability": "math", "evaluator": "numeric_tolerance", "expected": 3.14159, "tolerance": 0.001},
    ]
    baseline = {"logic-1": {"answer": 42}, "language-1": "привет,   МИР", "math-1": 3.141}
    candidate = {"logic-1": {"answer": 42}, "language-1": "Привет, мир", "math-1": 3.1416}

    result = compare_capability_predictions(cases, baseline, candidate)

    assert result["passed"] is True
    assert result["capability_count"] == 3
    assert result["baseline"]["macro_score"] == 1.0
    assert result["candidate"]["macro_score"] == 1.0
    assert len(result["dataset_fingerprint"]) == 64


def test_capability_benchmark_detects_per_capability_regression():
    cases = [
        {"case_id": "logic-1", "capability": "logic", "evaluator": "exact_match", "expected": "A"},
        {"case_id": "logic-2", "capability": "logic", "evaluator": "exact_match", "expected": "B"},
        {"case_id": "math-1", "capability": "math", "evaluator": "numeric_tolerance", "expected": 10, "tolerance": 0},
    ]
    baseline = {"logic-1": "A", "logic-2": "B", "math-1": 10}
    candidate = {"logic-1": "wrong", "logic-2": "B", "math-1": 10}

    result = compare_capability_predictions(cases, baseline, candidate)

    assert result["passed"] is False
    assert result["regressed_capabilities"] == ["logic"]
    assert result["capability_deltas"]["logic"] == -0.5


def test_capability_benchmark_uses_equal_capability_weight_not_case_count():
    cases = [
        {"case_id": "logic-1", "capability": "logic", "evaluator": "exact_match", "expected": "A"},
        {"case_id": "logic-2", "capability": "logic", "evaluator": "exact_match", "expected": "B"},
        {"case_id": "logic-3", "capability": "logic", "evaluator": "exact_match", "expected": "C"},
        {"case_id": "math-1", "capability": "math", "evaluator": "exact_match", "expected": "42"},
    ]
    predictions = {"logic-1": "A", "logic-2": "B", "logic-3": "C", "math-1": "wrong"}

    result = compare_capability_predictions(cases, predictions, predictions)

    assert result["candidate"]["macro_score"] == 0.5


def test_capability_benchmark_rejects_missing_or_extra_predictions():
    cases = [{"case_id": "one", "capability": "logic", "evaluator": "exact_match", "expected": 1}]
    for predictions in ({}, {"one": 1, "extra": 2}):
        try:
            compare_capability_predictions(cases, predictions, predictions)
        except ValueError as exc:
            assert "exactly the benchmark case IDs" in str(exc)
        else:
            raise AssertionError("invalid prediction mapping was accepted")


def test_capability_benchmark_rejects_non_finite_numbers_and_invalid_tolerance():
    cases = [{"case_id": "n", "capability": "math", "evaluator": "numeric_tolerance", "expected": 1, "tolerance": 0.1}]
    try:
        compare_capability_predictions(cases, {"n": float("nan")}, {"n": 1})
    except ValueError as exc:
        assert "finite number" in str(exc)
    else:
        raise AssertionError("NaN prediction was accepted")

    try:
        compare_capability_predictions(cases, {"n": 1}, {"n": 1}, max_regression=1.1)
    except ValueError as exc:
        assert "between 0 and 1" in str(exc)
    else:
        raise AssertionError("invalid regression tolerance was accepted")


def test_capability_benchmark_fingerprint_is_order_independent():
    first = [
        {"case_id": "b", "capability": "language", "evaluator": "normalized_text", "expected": "OK"},
        {"case_id": "a", "capability": "logic", "evaluator": "exact_match", "expected": 1},
    ]
    second = list(reversed(first))
    predictions = {"a": 1, "b": "ok"}

    left = compare_capability_predictions(first, predictions, predictions)
    right = compare_capability_predictions(second, predictions, predictions)

    assert left["dataset_fingerprint"] == right["dataset_fingerprint"]



def test_capability_benchmark_rejects_malformed_evaluator_and_oversized_expected_value():
    malformed = [
        {"case_id": "x", "capability": "logic", "evaluator": [], "expected": 1},
        {"case_id": "x", "capability": "logic", "evaluator": "exact_match", "expected": "x" * 10001},
    ]
    for case in malformed:
        try:
            compare_capability_predictions([case], {"x": 1}, {"x": 1})
        except ValueError:
            pass
        else:
            raise AssertionError("malformed or oversized benchmark case was accepted")


def test_capability_benchmark_rejects_huge_integer_numeric_overflow():
    cases = [{"case_id": "n", "capability": "math", "evaluator": "numeric_tolerance", "expected": 1, "tolerance": 0}]
    huge = 10 ** 10000
    try:
        compare_capability_predictions(cases, {"n": huge}, {"n": 1})
    except ValueError as exc:
        assert "finite number" in str(exc)
    else:
        raise AssertionError("overflowing numeric prediction was accepted")
