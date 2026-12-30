"""PostgreSQL integration tests for durable, versioned learning benchmarks."""
import os

import pytest
from fastapi.testclient import TestClient

import main
import learning_benchmark_api
import learning_strategy_api


DATABASE_URL = os.getenv("DATABASE_URL", "")
pytestmark = pytest.mark.skipif(
    not DATABASE_URL,
    reason="requires an isolated disposable PostgreSQL DATABASE_URL",
)


@pytest.fixture(autouse=True)
def isolated_benchmark_store():
    main.DATABASE_URL = DATABASE_URL
    main._learning_schema_ready = False
    learning_benchmark_api._schema_ready = False
    learning_strategy_api._schema_ready = False
    learning_strategy_api._run_link_ready = False
    main.app.dependency_overrides[main.require_creator_session] = lambda: None
    with main.learning_connection() as conn:
        learning_benchmark_api.ensure_benchmark_schema(conn)
        learning_strategy_api.ensure_strategy_schema(conn)
        learning_strategy_api.ensure_strategy_run_link(conn)
        conn.execute(
            "TRUNCATE omnia_learning_benchmark_runs, omnia_learning_benchmark_datasets, "
            "omnia_learning_benchmark_strategies, omnia_learning_proposals, omnia_learning_lessons RESTART IDENTITY CASCADE"
        )
    yield
    with main.learning_connection() as conn:
        conn.execute(
            "TRUNCATE omnia_learning_benchmark_runs, omnia_learning_benchmark_datasets, "
            "omnia_learning_benchmark_strategies, omnia_learning_proposals, omnia_learning_lessons RESTART IDENTITY CASCADE"
        )
    main.app.dependency_overrides.pop(main.require_creator_session, None)


def sample_strategy():
    return {
        "schema_version": 1,
        "strategy_id": "lexical-postgres",
        "version": "1.0.0",
        "description": "Baseline PostgreSQL full-text retrieval ranking",
        "retrieval_mode": "postgres_fts",
        "parameters": {
            "candidate_limit": 300,
            "result_limit": 12,
            "coverage_weight": 0.55,
            "density_weight": 0.20,
            "full_text_weight": 0.25,
            "minimum_score": 0.12,
        },
    }


def sample_dataset():
    return {
        "schema_version": 1,
        "dataset_id": "retrieval-core-v1",
        "cases": [
            {
                "query_id": "q-001",
                "query": "проверка поиска уроков памяти",
                "relevant_ids": [11],
                "annotation_basis": "Проверено создателем по исходному запросу и содержимому урока.",
            },
            {
                "query_id": "q-002",
                "query": "проверка второго контрольного запроса",
                "relevant_ids": [22],
                "annotation_basis": "Проверено создателем по исходному запросу и содержимому урока.",
            },
        ],
    }


def test_postgres_benchmark_dataset_is_content_addressed_and_idempotent():
    client = TestClient(main.app)
    payload = {"dataset": sample_dataset()}
    first = client.post("/v1/learning/benchmarks/datasets", json=payload)
    second = client.post("/v1/learning/benchmarks/datasets", json=payload)

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["item"]["fingerprint"] == second.json()["item"]["fingerprint"]
    assert first.json()["item"]["id"] == second.json()["item"]["id"]

    listed = client.get("/v1/learning/benchmarks/datasets")
    assert len(listed.json()["items"]) == 1
    assert listed.json()["items"][0]["dataset_id"] == "retrieval-core-v1"


def test_postgres_benchmark_runs_persist_metrics_and_failed_regressions():
    client = TestClient(main.app)
    created = client.post(
        "/v1/learning/benchmarks/datasets", json={"dataset": sample_dataset()}
    )
    dataset = created.json()["item"]
    strategy = client.post(
        "/v1/learning/benchmarks/strategies", json={"manifest": sample_strategy()}
    )
    assert strategy.status_code == 200
    base = {
        "dataset_id": dataset["dataset_id"],
        "dataset_fingerprint": dataset["fingerprint"],
        "strategy_id": "lexical-postgres",
        "baseline_by_query": {"q-001": [11, 12], "q-002": [22]},
        "candidate_by_query": {"q-001": [11, 13], "q-002": [22]},
    }
    passed = client.post(
        "/v1/learning/benchmarks/runs",
        json={**base, "strategy_version": "1.0.0"},
    )
    assert passed.status_code == 200
    assert passed.json()["result"]["passed"] is True
    version_11 = sample_strategy()
    version_11["version"] = "1.1.0"
    version_11["parameters"]["minimum_score"] = 0.13
    registered_11 = client.post(
        "/v1/learning/benchmarks/strategies", json={"manifest": version_11}
    )
    assert registered_11.status_code == 200

    regressed = client.post(
        "/v1/learning/benchmarks/runs",
        json={
            **base,
            "strategy_version": "1.1.0",
            "baseline_by_query": {"q-001": [11], "q-002": [22]},
            "candidate_by_query": {"q-001": [11], "q-002": [99]},
        },
    )
    assert regressed.status_code == 200
    assert regressed.json()["result"]["passed"] is False
    assert regressed.json()["result"]["regressed_queries"] == ["q-002"]

    history = client.get("/v1/learning/benchmarks/runs").json()["items"]
    assert len(history) == 2
    assert history[0]["strategy_version"] == "1.1.0"
    assert history[0]["result"]["regressed_queries"] == ["q-002"]
    assert len(history[0]["strategy_fingerprint"]) == 64


def test_postgres_benchmark_strategy_is_immutable_and_idempotent():
    client = TestClient(main.app)
    payload = {"manifest": sample_strategy()}
    first = client.post("/v1/learning/benchmarks/strategies", json=payload)
    second = client.post("/v1/learning/benchmarks/strategies", json=payload)
    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["item"]["id"] == second.json()["item"]["id"]
    assert first.json()["item"]["fingerprint"] == second.json()["item"]["fingerprint"]

    changed = sample_strategy()
    changed["description"] = "Attempted mutation of an existing version"
    conflict = client.post(
        "/v1/learning/benchmarks/strategies", json={"manifest": changed}
    )
    assert conflict.status_code == 409

    detail = client.get(
        "/v1/learning/benchmarks/strategies/lexical-postgres/1.0.0"
    )
    assert detail.status_code == 200
    assert detail.json()["item"]["manifest"]["description"] == sample_strategy()["description"]
    assert len(client.get("/v1/learning/benchmarks/strategies").json()["items"]) == 1


def test_postgres_benchmark_run_requires_registered_strategy_version():
    client = TestClient(main.app)
    dataset = client.post(
        "/v1/learning/benchmarks/datasets", json={"dataset": sample_dataset()}
    ).json()["item"]
    response = client.post(
        "/v1/learning/benchmarks/runs",
        json={
            "dataset_id": dataset["dataset_id"],
            "dataset_fingerprint": dataset["fingerprint"],
            "strategy_id": "not-registered",
            "strategy_version": "1.0.0",
            "baseline_by_query": {"q-001": [11], "q-002": [22]},
            "candidate_by_query": {"q-001": [11], "q-002": [22]},
        },
    )
    assert response.status_code == 404


def test_postgres_benchmark_run_rejects_unknown_dataset_fingerprint():
    client = TestClient(main.app)
    response = client.post(
        "/v1/learning/benchmarks/runs",
        json={
            "dataset_id": "missing-dataset",
            "dataset_fingerprint": "0" * 64,
            "strategy_id": "lexical-postgres",
            "strategy_version": "1.0.0",
            "baseline_by_query": {"q-001": [11]},
            "candidate_by_query": {"q-001": [11]},
        },
    )
    assert response.status_code == 404


def test_postgres_benchmark_run_rejects_query_set_mismatch():
    client = TestClient(main.app)
    dataset = client.post(
        "/v1/learning/benchmarks/datasets", json={"dataset": sample_dataset()}
    ).json()["item"]
    strategy = client.post(
        "/v1/learning/benchmarks/strategies", json={"manifest": sample_strategy()}
    )
    assert strategy.status_code == 200
    response = client.post(
        "/v1/learning/benchmarks/runs",
        json={
            "dataset_id": dataset["dataset_id"],
            "dataset_fingerprint": dataset["fingerprint"],
            "strategy_id": "lexical-postgres",
            "strategy_version": "1.0.0",
            "baseline_by_query": {"q-001": [11], "q-002": [22]},
            "candidate_by_query": {"q-001": [11]},
        },
    )
    assert response.status_code == 422
