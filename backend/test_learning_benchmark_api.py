"""Pure validation tests for the creator-controlled benchmark API."""
import pytest
from pydantic import ValidationError
from fastapi import HTTPException

from learning_benchmark_api import (
    MIN_GOVERNANCE_BENCHMARK_QUERIES,
    require_minimum_governance_query_coverage,
    BenchmarkRunWrite,
    StrategyActivationWrite,
    StrategyDecisionWrite,
)


def valid_payload():
    return {
        "dataset_id": "retrieval-v1",
        "dataset_fingerprint": "a" * 64,
        "strategy_id": "lexical",
        "strategy_version": "1.0.0",
        "baseline_by_query": {"q-1": [1, 2]},
        "candidate_by_query": {"q-1": [1, 3]},
    }


def test_benchmark_run_accepts_bounded_valid_payload():
    request = BenchmarkRunWrite(**valid_payload())
    assert request.k == 10
    assert request.max_regression == 0.0


@pytest.mark.parametrize("bad_k", [True, 1.5, "10", 0, 101])
def test_benchmark_run_rejects_invalid_k(bad_k):
    payload = valid_payload()
    payload["k"] = bad_k
    with pytest.raises(ValidationError):
        BenchmarkRunWrite(**payload)


@pytest.mark.parametrize("bad_id", [True, 1.5, "4", 0, -1])
def test_benchmark_run_rejects_non_positive_or_non_integer_rank_ids(bad_id):
    payload = valid_payload()
    payload["candidate_by_query"] = {"q-1": [bad_id]}
    with pytest.raises(ValidationError):
        BenchmarkRunWrite(**payload)


@pytest.mark.parametrize("bad_tolerance", [float("nan"), float("inf"), -0.1, 1.1])
def test_benchmark_run_rejects_invalid_regression_tolerance(bad_tolerance):
    payload = valid_payload()
    payload["max_regression"] = bad_tolerance
    with pytest.raises(ValidationError):
        BenchmarkRunWrite(**payload)


def test_benchmark_run_rejects_blank_or_overlong_query_ids():
    for query_id in [" ", "x" * 121]:
        payload = valid_payload()
        payload["baseline_by_query"] = {query_id: [1]}
        with pytest.raises(ValidationError, match="query IDs"):
            BenchmarkRunWrite(**payload)


def test_benchmark_run_rejects_excessive_rankings_and_query_counts():
    payload = valid_payload()
    payload["candidate_by_query"] = {"q-1": list(range(1, 10002))}
    with pytest.raises(ValidationError):
        BenchmarkRunWrite(**payload)

    payload = valid_payload()
    payload["baseline_by_query"] = {f"q-{index}": [1] for index in range(1001)}
    with pytest.raises(ValidationError):
        BenchmarkRunWrite(**payload)


def test_benchmark_run_rejects_rank_ids_outside_postgres_bigint_range():
    payload = valid_payload()
    payload["candidate_by_query"] = {"q-1": [9_223_372_036_854_775_808]}
    with pytest.raises(ValidationError):
        BenchmarkRunWrite(**payload)


@pytest.mark.parametrize("model", [StrategyActivationWrite, StrategyDecisionWrite])
def test_strategy_governance_rejects_run_ids_outside_postgres_bigint_range(model):
    payload = {
        "benchmark_run_id": 9_223_372_036_854_775_808,
        "reason": "validated benchmark approval",
    }
    if model is StrategyDecisionWrite:
        payload["decision"] = "approve"
    with pytest.raises(ValidationError):
        model(**payload)


def test_benchmark_run_rejects_excessive_aggregate_ranking_ids():
    payload = valid_payload()
    payload["baseline_by_query"] = {
        f"q-{index}": list(range(1, 10_001)) for index in range(11)
    }
    with pytest.raises(ValidationError, match="100000 ranking IDs in total"):
        BenchmarkRunWrite(**payload)


@pytest.mark.parametrize("bad_tolerance", [True, False])
def test_benchmark_run_rejects_boolean_regression_tolerance(bad_tolerance):
    payload = valid_payload()
    payload["max_regression"] = bad_tolerance
    with pytest.raises(ValidationError, match="JSON number"):
        BenchmarkRunWrite(**payload)


@pytest.mark.parametrize("bad_tolerance", [True, False])
def test_retrieval_benchmark_run_rejects_boolean_regression_tolerance(bad_tolerance):
    from learning_benchmark_api import BenchmarkRetrievalRunWrite

    payload = {
        "dataset_id": "retrieval-v1",
        "dataset_fingerprint": "a" * 64,
        "baseline_strategy_id": "lexical",
        "baseline_strategy_version": "1.0.0",
        "candidate_strategy_id": "semantic",
        "candidate_strategy_version": "1.0.0",
        "max_regression": bad_tolerance,
    }
    with pytest.raises(ValidationError, match="JSON number"):
        BenchmarkRetrievalRunWrite(**payload)


@pytest.mark.parametrize("bad_tolerance", ["0.25", "1", True, False])
def test_benchmark_apis_reject_non_numeric_json_regression_tolerance(bad_tolerance):
    from learning_benchmark_api import BenchmarkRetrievalRunWrite

    direct = valid_payload()
    direct["max_regression"] = bad_tolerance
    with pytest.raises(ValidationError, match="JSON number"):
        BenchmarkRunWrite(**direct)

    retrieval = {
        "dataset_id": "retrieval-v1",
        "dataset_fingerprint": "a" * 64,
        "baseline_strategy_id": "lexical",
        "baseline_strategy_version": "1.0.0",
        "candidate_strategy_id": "semantic",
        "candidate_strategy_version": "1.0.0",
        "max_regression": bad_tolerance,
    }
    with pytest.raises(ValidationError, match="JSON number"):
        BenchmarkRetrievalRunWrite(**retrieval)



@pytest.mark.parametrize("query_count", [0, 1, 2, 3, 4])
def test_strategy_governance_rejects_insufficient_benchmark_query_coverage(query_count):
    verified_run = {
        "dataset": {"content": {"cases": [{} for _ in range(query_count)]}}
    }
    with pytest.raises(HTTPException) as error:
        require_minimum_governance_query_coverage(verified_run)
    assert error.value.status_code == 409
    assert str(MIN_GOVERNANCE_BENCHMARK_QUERIES) in error.value.detail


def test_strategy_governance_accepts_minimum_benchmark_query_coverage():
    verified_run = {
        "dataset": {"content": {"cases": [{} for _ in range(MIN_GOVERNANCE_BENCHMARK_QUERIES)]}}
    }
    assert require_minimum_governance_query_coverage(verified_run) == MIN_GOVERNANCE_BENCHMARK_QUERIES
