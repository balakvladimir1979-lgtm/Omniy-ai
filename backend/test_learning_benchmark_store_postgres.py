"""PostgreSQL integration tests for durable, versioned learning benchmarks.

Run only against an isolated disposable PostgreSQL database.
"""
import os

import pytest

import main


DATABASE_URL = os.getenv("DATABASE_URL", "")
pytestmark = pytest.mark.skipif(
    not DATABASE_URL,
    reason="requires an isolated disposable PostgreSQL DATABASE_URL",
)


@pytest.fixture(autouse=True)
def isolated_benchmark_store():
    main.DATABASE_URL = DATABASE_URL
    main._learning_schema_ready = False
    with main.learning_connection() as conn:
        conn.execute(
            "TRUNCATE omnia_learning_benchmark_runs, omnia_learning_benchmark_datasets, "
            "omnia_learning_proposals, omnia_learning_lessons RESTART IDENTITY CASCADE"
        )
    yield
    with main.learning_connection() as conn:
        conn.execute(
            "TRUNCATE omnia_learning_benchmark_runs, omnia_learning_benchmark_datasets, "
            "omnia_learning_proposals, omnia_learning_lessons RESTART IDENTITY CASCADE"
        )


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
    request = main.LearningBenchmarkDatasetWrite(dataset=sample_dataset())
    first = main.create_learning_benchmark_dataset(request, None)
    second = main.create_learning_benchmark_dataset(request, None)

    assert first["item"]["fingerprint"] == second["item"]["fingerprint"]
    assert first["item"]["id"] == second["item"]["id"]

    listed = main.list_learning_benchmark_datasets(None)
    assert len(listed["items"]) == 1
    assert listed["items"][0]["dataset_id"] == "retrieval-core-v1"


def test_postgres_benchmark_runs_persist_metrics_and_failed_regressions():
    dataset = main.create_learning_benchmark_dataset(
        main.LearningBenchmarkDatasetWrite(dataset=sample_dataset()), None
    )["item"]
    request = main.LearningBenchmarkRunWrite(
        dataset_id=dataset["dataset_id"],
        dataset_fingerprint=dataset["fingerprint"],
        strategy_id="lexical-postgres",
        strategy_version="1.0.0",
        baseline_by_query={"q-001": [11, 12], "q-002": [22]},
        candidate_by_query={"q-001": [11, 13], "q-002": [22]},
    )
    passed = main.create_learning_benchmark_run(request, None)
    assert passed["result"]["passed"] is True
    assert passed["item"]["passed"] is True

    regressed = main.create_learning_benchmark_run(
        main.LearningBenchmarkRunWrite(
            dataset_id=dataset["dataset_id"],
            dataset_fingerprint=dataset["fingerprint"],
            strategy_id="lexical-postgres",
            strategy_version="1.1.0",
            baseline_by_query={"q-001": [11], "q-002": [22]},
            candidate_by_query={"q-001": [11], "q-002": [99]},
        ),
        None,
    )
    assert regressed["result"]["passed"] is False
    assert regressed["result"]["regressed_queries"] == ["q-002"]

    history = main.list_learning_benchmark_runs(None)
    assert len(history["items"]) == 2
    assert history["items"][0]["strategy_version"] == "1.1.0"
    assert history["items"][0]["result"]["regressed_queries"] == ["q-002"]


def test_postgres_benchmark_run_rejects_unknown_dataset_fingerprint():
    request = main.LearningBenchmarkRunWrite(
        dataset_id="missing-dataset",
        dataset_fingerprint="0" * 64,
        strategy_id="lexical-postgres",
        strategy_version="1.0.0",
        baseline_by_query={"q-001": [11]},
        candidate_by_query={"q-001": [11]},
    )
    with pytest.raises(main.HTTPException) as missing:
        main.create_learning_benchmark_run(request, None)
    assert missing.value.status_code == 404


def test_postgres_benchmark_run_rejects_query_set_mismatch():
    dataset = main.create_learning_benchmark_dataset(
        main.LearningBenchmarkDatasetWrite(dataset=sample_dataset()), None
    )["item"]
    request = main.LearningBenchmarkRunWrite(
        dataset_id=dataset["dataset_id"],
        dataset_fingerprint=dataset["fingerprint"],
        strategy_id="lexical-postgres",
        strategy_version="1.0.0",
        baseline_by_query={"q-001": [11], "q-002": [22]},
        candidate_by_query={"q-001": [11]},
    )
    with pytest.raises(main.HTTPException) as invalid:
        main.create_learning_benchmark_run(request, None)
    assert invalid.value.status_code == 422
