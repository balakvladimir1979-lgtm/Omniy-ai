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
    main._learning_schema_ready = False
    learning_benchmark_api._schema_ready = False
    learning_strategy_api._schema_ready = False
    learning_strategy_api._run_link_ready = False
    learning_benchmark_api._decision_schema_ready = False
    learning_benchmark_api._activation_schema_ready = False
    main.app.dependency_overrides[main.require_creator_session] = lambda: None
    with main.learning_connection() as conn:
        learning_benchmark_api.ensure_benchmark_schema(conn)
        learning_strategy_api.ensure_strategy_schema(conn)
        learning_strategy_api.ensure_strategy_run_link(conn)
        learning_benchmark_api.ensure_strategy_decision_schema(conn)
        learning_benchmark_api.ensure_strategy_activation_schema(conn)
        for table_name in (
            "omnia_learning_strategy_activation_events",
            "omnia_learning_strategy_decisions",
            "omnia_learning_benchmark_runs",
            "omnia_learning_benchmark_datasets",
            "omnia_learning_benchmark_strategies",
        ):
            conn.execute(f"ALTER TABLE {table_name} DISABLE TRIGGER USER")
        conn.execute(
            "TRUNCATE omnia_learning_strategy_activation_events, omnia_learning_strategy_activation_state, omnia_learning_strategy_decisions, omnia_learning_benchmark_runs, omnia_learning_benchmark_datasets, "
            "omnia_learning_benchmark_strategies, omnia_learning_proposals, omnia_learning_lessons RESTART IDENTITY CASCADE"
        )
        for table_name in (
            "omnia_learning_strategy_activation_events",
            "omnia_learning_strategy_decisions",
            "omnia_learning_benchmark_runs",
            "omnia_learning_benchmark_datasets",
            "omnia_learning_benchmark_strategies",
        ):
            conn.execute(f"ALTER TABLE {table_name} ENABLE TRIGGER USER")
    yield
    with main.learning_connection() as conn:
        for table_name in (
            "omnia_learning_strategy_activation_events",
            "omnia_learning_strategy_decisions",
            "omnia_learning_benchmark_runs",
            "omnia_learning_benchmark_datasets",
            "omnia_learning_benchmark_strategies",
        ):
            conn.execute(f"ALTER TABLE {table_name} DISABLE TRIGGER USER")
        conn.execute(
            "TRUNCATE omnia_learning_strategy_activation_events, omnia_learning_strategy_activation_state, omnia_learning_strategy_decisions, omnia_learning_benchmark_runs, omnia_learning_benchmark_datasets, "
            "omnia_learning_benchmark_strategies, omnia_learning_proposals, omnia_learning_lessons RESTART IDENTITY CASCADE"
        )
        for table_name in (
            "omnia_learning_strategy_activation_events",
            "omnia_learning_strategy_decisions",
            "omnia_learning_benchmark_runs",
            "omnia_learning_benchmark_datasets",
            "omnia_learning_benchmark_strategies",
        ):
            conn.execute(f"ALTER TABLE {table_name} ENABLE TRIGGER USER")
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
    run_id = passed.json()["item"]["id"]
    detail = client.get(f"/v1/learning/benchmarks/runs/{run_id}")
    assert detail.status_code == 200
    assert detail.json()["integrity"] == {
        "dataset_verified": True,
        "strategy_verified": True,
        "result_verified": True,
        "execution_verified": None,
        "legacy_strategy_reference": False,
        "legacy_result_reference": False,
    }
    assert detail.json()["dataset"]["fingerprint"] == dataset["fingerprint"]
    assert detail.json()["strategy"]["fingerprint"] == strategy.json()["item"]["fingerprint"]
    assert detail.json()["item"]["result"] == passed.json()["result"]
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
    assert len(history[0]["result_fingerprint"]) == 64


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



def test_postgres_benchmark_run_detail_rejects_missing_and_invalid_ids():
    client = TestClient(main.app)
    assert client.get("/v1/learning/benchmarks/runs/999999").status_code == 404
    assert client.get("/v1/learning/benchmarks/runs/0").status_code == 422


def test_postgres_benchmark_run_detail_detects_dataset_tampering():
    client = TestClient(main.app)
    dataset = client.post(
        "/v1/learning/benchmarks/datasets", json={"dataset": sample_dataset()}
    ).json()["item"]
    client.post(
        "/v1/learning/benchmarks/strategies", json={"manifest": sample_strategy()}
    )
    created = client.post(
        "/v1/learning/benchmarks/runs",
        json={
            "dataset_id": dataset["dataset_id"],
            "dataset_fingerprint": dataset["fingerprint"],
            "strategy_id": "lexical-postgres",
            "strategy_version": "1.0.0",
            "baseline_by_query": {"q-001": [11], "q-002": [22]},
            "candidate_by_query": {"q-001": [11], "q-002": [22]},
        },
    )
    assert created.status_code == 200
    with main.learning_connection() as conn:
        conn.execute("ALTER TABLE omnia_learning_benchmark_datasets DISABLE TRIGGER USER")
        conn.execute(
            """
            UPDATE omnia_learning_benchmark_datasets
            SET content = jsonb_set(content, '{cases,0,relevant_ids}', '[999]'::jsonb)
            WHERE dataset_id = %s AND fingerprint = %s
            """,
            (dataset["dataset_id"], dataset["fingerprint"]),
        )
        conn.execute("ALTER TABLE omnia_learning_benchmark_datasets ENABLE TRIGGER USER")
    detail = client.get(f"/v1/learning/benchmarks/runs/{created.json()['item']['id']}")
    assert detail.status_code == 500
    assert detail.json()["detail"] == "Stored benchmark dataset fingerprint or identity mismatch"


def test_postgres_benchmark_run_detail_supports_legacy_runs_without_strategy_link():
    client = TestClient(main.app)
    dataset = client.post(
        "/v1/learning/benchmarks/datasets", json={"dataset": sample_dataset()}
    ).json()["item"]
    with main.learning_connection() as conn:
        dataset_row = conn.execute(
            """
            SELECT id FROM omnia_learning_benchmark_datasets
            WHERE dataset_id = %s AND fingerprint = %s
            """,
            (dataset["dataset_id"], dataset["fingerprint"]),
        ).fetchone()
        row = conn.execute(
            """
            INSERT INTO omnia_learning_benchmark_runs
                (dataset_row_id, strategy_id, strategy_version, k, max_regression, result, passed)
            VALUES (%s, 'legacy-strategy', '0.9.0', 10, 0.0, '{"passed": true}'::jsonb, TRUE)
            RETURNING id
            """,
            (dataset_row["id"],),
        ).fetchone()
    detail = client.get(f"/v1/learning/benchmarks/runs/{row['id']}")
    assert detail.status_code == 200
    assert detail.json()["strategy"] is None
    assert detail.json()["integrity"] == {
        "dataset_verified": True,
        "strategy_verified": None,
        "result_verified": None,
        "execution_verified": None,
        "legacy_strategy_reference": True,
        "legacy_result_reference": True,
    }



def test_postgres_benchmark_run_detail_detects_strategy_tampering():
    client = TestClient(main.app)
    dataset = client.post(
        "/v1/learning/benchmarks/datasets", json={"dataset": sample_dataset()}
    ).json()["item"]
    client.post(
        "/v1/learning/benchmarks/strategies", json={"manifest": sample_strategy()}
    )
    created = client.post(
        "/v1/learning/benchmarks/runs",
        json={
            "dataset_id": dataset["dataset_id"],
            "dataset_fingerprint": dataset["fingerprint"],
            "strategy_id": "lexical-postgres",
            "strategy_version": "1.0.0",
            "baseline_by_query": {"q-001": [11], "q-002": [22]},
            "candidate_by_query": {"q-001": [11], "q-002": [22]},
        },
    )
    assert created.status_code == 200
    with main.learning_connection() as conn:
        conn.execute("ALTER TABLE omnia_learning_benchmark_strategies DISABLE TRIGGER USER")
        conn.execute(
            """
            UPDATE omnia_learning_benchmark_strategies
            SET manifest = jsonb_set(manifest, '{description}', '"tampered"'::jsonb)
            WHERE strategy_id = 'lexical-postgres' AND version = '1.0.0'
            """
        )
        conn.execute("ALTER TABLE omnia_learning_benchmark_strategies ENABLE TRIGGER USER")
    detail = client.get(f"/v1/learning/benchmarks/runs/{created.json()['item']['id']}")
    assert detail.status_code == 500
    assert detail.json()["detail"] == "Stored strategy manifest fingerprint or identity mismatch"


def test_postgres_retrieval_benchmark_executes_live_baseline_and_candidate():
    client = TestClient(main.app)
    with main.learning_connection() as conn:
        lesson = conn.execute(
            """
            INSERT INTO omnia_learning_lessons(category, lesson, evidence)
            VALUES (%s, %s, %s)
            RETURNING id
            """,
            (
                "reasoning",
                "омния тест поиск надежный",
                "проверенная эталонная запись для испытания поиска",
            ),
        ).fetchone()
    dataset_payload = {
        "schema_version": 1,
        "dataset_id": "retrieval-execution-v1",
        "cases": [{
            "query_id": "query-live-001",
            "query": "омния тест поиск надежный",
            "relevant_ids": [lesson["id"]],
            "annotation_basis": "Запись создана в изолированном PostgreSQL тесте и проверена по точному совпадению.",
        }],
    }
    dataset = client.post(
        "/v1/learning/benchmarks/datasets", json={"dataset": dataset_payload}
    )
    assert dataset.status_code == 200

    baseline_manifest = sample_strategy()
    baseline = client.post(
        "/v1/learning/benchmarks/strategies",
        json={"manifest": baseline_manifest},
    )
    assert baseline.status_code == 200

    candidate_manifest = sample_strategy()
    candidate_manifest["version"] = "1.1.0"
    candidate_manifest["description"] = "Candidate with a deliberately strict score threshold"
    candidate_manifest["parameters"]["minimum_score"] = 0.99
    candidate = client.post(
        "/v1/learning/benchmarks/strategies",
        json={"manifest": candidate_manifest},
    )
    assert candidate.status_code == 200

    executed = client.post(
        "/v1/learning/benchmarks/retrieval-runs",
        json={
            "dataset_id": dataset.json()["item"]["dataset_id"],
            "dataset_fingerprint": dataset.json()["item"]["fingerprint"],
            "baseline_strategy_id": "lexical-postgres",
            "baseline_strategy_version": "1.0.0",
            "candidate_strategy_id": "lexical-postgres",
            "candidate_strategy_version": "1.1.0",
            "k": 1,
            "max_regression": 0.0,
        },
    )
    assert executed.status_code == 200
    result = executed.json()["result"]
    assert result["execution"]["mode"] == "server_side_retrieval"
    assert result["execution"]["baseline_by_query"]["query-live-001"] == [lesson["id"]]
    assert result["execution"]["candidate_by_query"]["query-live-001"] == []
    assert result["passed"] is False
    assert result["regressed_queries"] == ["query-live-001"]

    detail = client.get(
        f"/v1/learning/benchmarks/runs/{executed.json()['item']['id']}"
    )
    assert detail.status_code == 200
    assert detail.json()["integrity"]["strategy_verified"] is True
    assert detail.json()["integrity"]["result_verified"] is True
    assert detail.json()["integrity"]["execution_verified"] is True
    assert len(detail.json()["item"]["result_fingerprint"]) == 64
    assert detail.json()["item"]["result"]["execution"]["candidate_strategy"]["fingerprint"] == candidate.json()["item"]["fingerprint"]

    with main.learning_connection() as conn:
        conn.execute("ALTER TABLE omnia_learning_benchmark_strategies DISABLE TRIGGER USER")
        conn.execute(
            """
            UPDATE omnia_learning_benchmark_strategies
            SET manifest = jsonb_set(manifest, '{description}', '"tampered baseline"'::jsonb)
            WHERE strategy_id = 'lexical-postgres' AND version = '1.0.0'
            """
        )
        conn.execute("ALTER TABLE omnia_learning_benchmark_strategies ENABLE TRIGGER USER")
    tampered_baseline = client.get(
        f"/v1/learning/benchmarks/runs/{executed.json()['item']['id']}"
    )
    assert tampered_baseline.status_code == 500
    assert tampered_baseline.json()["detail"] == "Stored baseline strategy fingerprint or identity mismatch"



def test_postgres_retrieval_benchmark_uses_one_repeatable_read_lesson_snapshot(monkeypatch):
    client = TestClient(main.app)
    with main.learning_connection() as conn:
        lesson = conn.execute(
            """
            INSERT INTO omnia_learning_lessons(category, lesson, evidence)
            VALUES (%s, %s, %s)
            RETURNING id
            """,
            (
                "reasoning",
                "снимок benchmark стабильный урок",
                "доказательство для согласованного снимка поиска",
            ),
        ).fetchone()

    dataset_payload = {
        "schema_version": 1,
        "dataset_id": "retrieval-repeatable-read-v1",
        "cases": [
            {
                "query_id": f"snapshot-q{index}",
                "query": "снимок benchmark стабильный урок",
                "relevant_ids": [lesson["id"]],
                "annotation_basis": "Изолированная запись PostgreSQL для проверки согласованности снимка.",
            }
            for index in (1, 2)
        ],
    }
    dataset = client.post(
        "/v1/learning/benchmarks/datasets", json={"dataset": dataset_payload}
    )
    assert dataset.status_code == 200

    baseline_manifest = sample_strategy()
    baseline = client.post(
        "/v1/learning/benchmarks/strategies",
        json={"manifest": baseline_manifest},
    )
    assert baseline.status_code == 200

    candidate_manifest = sample_strategy()
    candidate_manifest["version"] = "1.1.0"
    candidate_manifest["description"] = "Same retrieval parameters for snapshot isolation test"
    candidate = client.post(
        "/v1/learning/benchmarks/strategies",
        json={"manifest": candidate_manifest},
    )
    assert candidate.status_code == 200

    original_retrieval = main.retrieve_relevant_learning_lessons
    mutation = {"done": False}

    def mutate_after_first_retrieval(query, limit, *, strategy_manifest=None, connection=None):
        result = original_retrieval(
            query,
            limit,
            strategy_manifest=strategy_manifest,
            connection=connection,
        )
        if not mutation["done"]:
            mutation["done"] = True
            with main.learning_connection() as writer:
                writer.execute(
                    """
                    UPDATE omnia_learning_lessons
                    SET lesson = %s, evidence = %s
                    WHERE id = %s
                    """,
                    ("изменённая запись", "теперь не соответствует запросу", lesson["id"]),
                )
        return result

    monkeypatch.setattr(
        main, "retrieve_relevant_learning_lessons", mutate_after_first_retrieval
    )
    executed = client.post(
        "/v1/learning/benchmarks/retrieval-runs",
        json={
            "dataset_id": dataset.json()["item"]["dataset_id"],
            "dataset_fingerprint": dataset.json()["item"]["fingerprint"],
            "baseline_strategy_id": "lexical-postgres",
            "baseline_strategy_version": "1.0.0",
            "candidate_strategy_id": "lexical-postgres",
            "candidate_strategy_version": "1.1.0",
            "k": 1,
            "max_regression": 0.0,
        },
    )
    assert executed.status_code == 200
    assert mutation["done"] is True
    execution = executed.json()["result"]["execution"]
    for query_id in ("snapshot-q1", "snapshot-q2"):
        assert execution["baseline_by_query"][query_id] == [lesson["id"]]
        assert execution["candidate_by_query"][query_id] == [lesson["id"]]

    with main.learning_connection() as conn:
        changed = conn.execute(
            "SELECT lesson FROM omnia_learning_lessons WHERE id = %s",
            (lesson["id"],),
        ).fetchone()
    assert changed["lesson"] == "изменённая запись"


def test_postgres_retrieval_benchmark_rejects_identical_baseline_and_candidate():
    client = TestClient(main.app)
    response = client.post(
        "/v1/learning/benchmarks/retrieval-runs",
        json={
            "dataset_id": "dataset",
            "dataset_fingerprint": "0" * 64,
            "baseline_strategy_id": "same",
            "baseline_strategy_version": "1.0.0",
            "candidate_strategy_id": "same",
            "candidate_strategy_version": "1.0.0",
        },
    )
    assert response.status_code == 422


def test_postgres_benchmark_run_detail_detects_result_tampering():
    client = TestClient(main.app)
    dataset = client.post(
        "/v1/learning/benchmarks/datasets", json={"dataset": sample_dataset()}
    ).json()["item"]
    client.post(
        "/v1/learning/benchmarks/strategies", json={"manifest": sample_strategy()}
    )
    created = client.post(
        "/v1/learning/benchmarks/runs",
        json={
            "dataset_id": dataset["dataset_id"],
            "dataset_fingerprint": dataset["fingerprint"],
            "strategy_id": "lexical-postgres",
            "strategy_version": "1.0.0",
            "baseline_by_query": {"q-001": [11], "q-002": [22]},
            "candidate_by_query": {"q-001": [11], "q-002": [22]},
        },
    )
    assert created.status_code == 200
    with main.learning_connection() as conn:
        conn.execute("ALTER TABLE omnia_learning_benchmark_runs DISABLE TRIGGER USER")
        conn.execute(
            """
            UPDATE omnia_learning_benchmark_runs
            SET result = jsonb_set(result, '{passed}', 'false'::jsonb)
            WHERE id = %s
            """,
            (created.json()["item"]["id"],),
        )
        conn.execute("ALTER TABLE omnia_learning_benchmark_runs ENABLE TRIGGER USER")
    detail = client.get(f"/v1/learning/benchmarks/runs/{created.json()['item']['id']}")
    assert detail.status_code == 500
    assert detail.json()["detail"] == "Stored benchmark result fingerprint mismatch"


def test_postgres_learning_evidence_tables_reject_update_delete_and_truncate():
    client = TestClient(main.app)
    dataset = client.post(
        "/v1/learning/benchmarks/datasets", json={"dataset": sample_dataset()}
    ).json()["item"]
    client.post(
        "/v1/learning/benchmarks/strategies", json={"manifest": sample_strategy()}
    )
    run = client.post(
        "/v1/learning/benchmarks/runs",
        json={
            "dataset_id": dataset["dataset_id"],
            "dataset_fingerprint": dataset["fingerprint"],
            "strategy_id": "lexical-postgres",
            "strategy_version": "1.0.0",
            "baseline_by_query": {"q-001": [11], "q-002": [22]},
            "candidate_by_query": {"q-001": [11], "q-002": [22]},
        },
    )
    assert run.status_code == 200

    statements = [
        "UPDATE omnia_learning_benchmark_datasets SET created_by = created_by",
        "DELETE FROM omnia_learning_benchmark_datasets",
        "TRUNCATE omnia_learning_benchmark_datasets CASCADE",
        "UPDATE omnia_learning_benchmark_strategies SET created_by = created_by",
        "DELETE FROM omnia_learning_benchmark_strategies",
        "TRUNCATE omnia_learning_benchmark_strategies CASCADE",
        "UPDATE omnia_learning_benchmark_runs SET created_by = created_by",
        "DELETE FROM omnia_learning_benchmark_runs",
        "TRUNCATE omnia_learning_benchmark_runs CASCADE",
    ]
    for statement in statements:
        with pytest.raises(Exception, match="immutable"):
            with main.learning_connection() as conn:
                conn.execute(statement)


def test_creator_can_approve_and_revoke_only_verified_passing_strategy():
    client = TestClient(main.app)
    with main.learning_connection() as conn:
        conn.execute(
            """
            INSERT INTO omnia_learning_lessons(category, lesson, evidence)
            VALUES (%s, %s, %s)
            """,
            (
                "reasoning",
                "контрольный урок для утверждения стратегии",
                "эталонная запись для проверки одинаковой выдачи",
            ),
        )
        lesson = conn.execute(
            """
            INSERT INTO omnia_learning_lessons(category, lesson, evidence)
            VALUES (%s, %s, %s)
            RETURNING id
            """,
            (
                "reasoning",
                "контрольный урок для утверждения стратегии",
                "эталонная запись для проверки одинаковой выдачи",
            ),
        ).fetchone()
    default_results = main.retrieve_relevant_learning_lessons(
        "контрольный урок для утверждения стратегии", 6
    )
    assert len(default_results) == 2
    dataset = client.post(
        "/v1/learning/benchmarks/datasets",
        json={"dataset": {
            "schema_version": 1,
            "dataset_id": "strategy-approval-v1",
            "cases": [
                {
                    "query_id": f"approval-q{index}",
                    "query": query,
                    "relevant_ids": [lesson["id"]],
                    "annotation_basis": "Эталонная запись создана в изолированном PostgreSQL тесте.",
                }
                for index, query in enumerate([
                    "контрольный урок",
                    "утверждения стратегии",
                    "контрольный стратегии",
                    "урок утверждения",
                    "контрольный урок стратегии",
                ], start=1)
            ],
        }},
    )
    assert dataset.status_code == 200

    baseline = sample_strategy()
    baseline_created = client.post(
        "/v1/learning/benchmarks/strategies", json={"manifest": baseline}
    )
    candidate = sample_strategy()
    candidate["version"] = "1.1.0"
    candidate["description"] = "Candidate evaluated for creator approval"
    candidate["parameters"]["result_limit"] = 1
    candidate_created = client.post(
        "/v1/learning/benchmarks/strategies", json={"manifest": candidate}
    )
    assert baseline_created.status_code == 200
    assert candidate_created.status_code == 200

    run = client.post(
        "/v1/learning/benchmarks/retrieval-runs",
        json={
            "dataset_id": dataset.json()["item"]["dataset_id"],
            "dataset_fingerprint": dataset.json()["item"]["fingerprint"],
            "baseline_strategy_id": "lexical-postgres",
            "baseline_strategy_version": "1.0.0",
            "candidate_strategy_id": "lexical-postgres",
            "candidate_strategy_version": "1.1.0",
            "k": 1,
            "max_regression": 0.0,
        },
    )
    assert run.status_code == 200
    assert run.json()["result"]["passed"] is True
    run_id = run.json()["item"]["id"]
    activation_before_approval = client.post(
        "/v1/learning/benchmarks/strategies/lexical-postgres/1.1.0/activate",
        json={"benchmark_run_id": run_id, "reason": "Без утверждения активация запрещена."},
    )
    assert activation_before_approval.status_code == 409
    assert activation_before_approval.json()["detail"] == (
        "Strategy activation requires a current creator approval for this exact benchmark run"
    )

    approval = client.post(
        "/v1/learning/benchmarks/strategies/lexical-postgres/1.1.0/decisions",
        json={
            "decision": "approve",
            "benchmark_run_id": run_id,
            "reason": "Проверка на эталонном наборе пройдена без регрессии.",
        },
    )
    assert approval.status_code == 200
    assert approval.json()["status"] == "approved"
    assert approval.json()["activation_policy"] == (
        "creator_approval_is_audit_only_and_does_not_activate_live_retrieval"
    )

    activation = client.post(
        "/v1/learning/benchmarks/strategies/lexical-postgres/1.1.0/activate",
        json={
            "benchmark_run_id": run_id,
            "reason": "Создатель отдельно разрешил запуск проверенной версии.",
        },
    )
    assert activation.status_code == 200
    assert activation.json()["status"] == "active"
    duplicate_activation = client.post(
        "/v1/learning/benchmarks/strategies/lexical-postgres/1.1.0/activate",
        json={"benchmark_run_id": run_id, "reason": "Повторная активация запрещена."},
    )
    assert duplicate_activation.status_code == 409
    active_state = client.get("/v1/learning/benchmarks/strategies/active")
    assert active_state.status_code == 200
    assert active_state.json()["status"] == "active"
    assert active_state.json()["strategy"]["version"] == "1.1.0"
    with main.learning_connection() as conn:
        active_manifest = learning_benchmark_api.load_active_learning_strategy_manifest(conn)
    assert active_manifest["version"] == "1.1.0"
    active_results = main.retrieve_relevant_learning_lessons(
        "контрольный урок для утверждения стратегии", 6
    )
    assert len(active_results) == 1
    assert active_results[0]["id"] == lesson["id"]

    duplicate = client.post(
        "/v1/learning/benchmarks/strategies/lexical-postgres/1.1.0/decisions",
        json={"decision": "approve", "benchmark_run_id": run_id, "reason": "Повторное утверждение."},
    )
    assert duplicate.status_code == 409

    revoked = client.post(
        "/v1/learning/benchmarks/strategies/lexical-postgres/1.1.0/decisions",
        json={
            "decision": "revoke",
            "benchmark_run_id": run_id,
            "reason": "Создатель отозвал разрешение после дополнительной проверки.",
        },
    )
    assert revoked.status_code == 200
    assert revoked.json()["status"] == "revoked"
    revoked_active_state = client.get("/v1/learning/benchmarks/strategies/active")
    assert revoked_active_state.status_code == 200
    assert revoked_active_state.json()["status"] == (
        "approval_or_activation_integrity_invalid_fallback_to_defaults"
    )
    with main.learning_connection() as conn:
        assert learning_benchmark_api.load_active_learning_strategy_manifest(conn) is None
    default_after_revoke = main.retrieve_relevant_learning_lessons(
        "контрольный урок для утверждения стратегии", 6
    )
    assert len(default_after_revoke) == 2

    rollback = client.post(
        "/v1/learning/benchmarks/strategies/active/rollback",
        json={"reason": "Отзыв разрешения требует возврата к встроенной стратегии."},
    )
    assert rollback.status_code == 200
    assert rollback.json()["status"] == "defaults_restored"
    assert client.get("/v1/learning/benchmarks/strategies/active").json()["status"] == "defaults"
    duplicate_rollback = client.post(
        "/v1/learning/benchmarks/strategies/active/rollback",
        json={"reason": "Повторный откат при уже активных настройках по умолчанию."},
    )
    assert duplicate_rollback.status_code == 409
    for statement in (
        "UPDATE omnia_learning_strategy_activation_events SET reason = reason",
        "DELETE FROM omnia_learning_strategy_activation_events",
        "TRUNCATE omnia_learning_strategy_activation_events",
    ):
        with pytest.raises(Exception, match="immutable"):
            with main.learning_connection() as conn:
                conn.execute(statement)

    stale_reapproval = client.post(
        "/v1/learning/benchmarks/strategies/lexical-postgres/1.1.0/decisions",
        json={
            "decision": "approve",
            "benchmark_run_id": run_id,
            "reason": "Повторное утверждение на старом испытании запрещено.",
        },
    )
    assert stale_reapproval.status_code == 409
    assert stale_reapproval.json()["detail"] == (
        "A new verified benchmark run is required after rejection or revocation"
    )

    history = client.get(
        "/v1/learning/benchmarks/strategies/lexical-postgres/1.1.0/decisions"
    )
    assert history.status_code == 200
    assert history.json()["status"] == "revoked"
    assert [item["decision"] for item in history.json()["items"]] == ["approve", "revoke"]

    for statement in (
        "UPDATE omnia_learning_strategy_decisions SET reason = reason",
        "DELETE FROM omnia_learning_strategy_decisions",
        "TRUNCATE omnia_learning_strategy_decisions",
    ):
        with pytest.raises(Exception, match="immutable"):
            with main.learning_connection() as conn:
                conn.execute(statement)


def test_strategy_approval_rejects_failed_or_unverified_benchmark_evidence():
    client = TestClient(main.app)
    with main.learning_connection() as conn:
        lesson = conn.execute(
            """
            INSERT INTO omnia_learning_lessons(category, lesson, evidence)
            VALUES (%s, %s, %s)
            RETURNING id
            """,
            (
                "reasoning",
                "реальный эталон для проверки регрессии",
                "эталон должен находиться базовой стратегией",
            ),
        ).fetchone()
    dataset = client.post(
        "/v1/learning/benchmarks/datasets",
        json={"dataset": {
            "schema_version": 1,
            "dataset_id": "strategy-approval-fail-v1",
            "cases": [
                {
                    "query_id": f"approval-fail-q{index}",
                    "query": query,
                    "relevant_ids": [lesson["id"]],
                    "annotation_basis": "Эталонная запись создана в изолированном PostgreSQL тесте.",
                }
                for index, query in enumerate([
                    "реальный эталон",
                    "проверки регрессии",
                    "эталон проверки",
                    "реальный регрессии",
                    "эталон для регрессии",
                ], start=1)
            ],
        }},
    )
    assert dataset.status_code == 200
    baseline = sample_strategy()
    candidate = sample_strategy()
    candidate["version"] = "1.2.0"
    candidate["description"] = "Candidate that must fail approval"
    candidate["parameters"]["minimum_score"] = 0.99
    client.post("/v1/learning/benchmarks/strategies", json={"manifest": baseline})
    client.post("/v1/learning/benchmarks/strategies", json={"manifest": candidate})
    run = client.post(
        "/v1/learning/benchmarks/retrieval-runs",
        json={
            "dataset_id": dataset.json()["item"]["dataset_id"],
            "dataset_fingerprint": dataset.json()["item"]["fingerprint"],
            "baseline_strategy_id": "lexical-postgres",
            "baseline_strategy_version": "1.0.0",
            "candidate_strategy_id": "lexical-postgres",
            "candidate_strategy_version": "1.2.0",
            "k": 1,
            "max_regression": 0.0,
        },
    )
    assert run.status_code == 200
    assert run.json()["result"]["passed"] is False
    failed_approval = client.post(
        "/v1/learning/benchmarks/strategies/lexical-postgres/1.2.0/decisions",
        json={
            "decision": "approve",
            "benchmark_run_id": run.json()["item"]["id"],
            "reason": "Эта заявка должна быть отклонена регрессионным барьером.",
        },
    )
    assert failed_approval.status_code == 409
    assert failed_approval.json()["detail"] == (
        "A strategy cannot be approved from a benchmark that failed its regression guard"
    )
    failed_activation = client.post(
        "/v1/learning/benchmarks/strategies/lexical-postgres/1.2.0/activate",
        json={
            "benchmark_run_id": run.json()["item"]["id"],
            "reason": "Проваленное испытание не должно активироваться.",
        },
    )
    assert failed_activation.status_code == 409
    assert failed_activation.json()["detail"] == "Only a passing benchmark can activate a strategy"


def test_strategy_approval_rejects_manually_supplied_rankings_without_execution_proof():
    client = TestClient(main.app)
    dataset = client.post(
        "/v1/learning/benchmarks/datasets", json={"dataset": sample_dataset()}
    ).json()["item"]
    client.post(
        "/v1/learning/benchmarks/strategies", json={"manifest": sample_strategy()}
    )
    run = client.post(
        "/v1/learning/benchmarks/runs",
        json={
            "dataset_id": dataset["dataset_id"],
            "dataset_fingerprint": dataset["fingerprint"],
            "strategy_id": "lexical-postgres",
            "strategy_version": "1.0.0",
            "baseline_by_query": {"q-001": [11], "q-002": [22]},
            "candidate_by_query": {"q-001": [11], "q-002": [22]},
        },
    )
    assert run.status_code == 200
    approval = client.post(
        "/v1/learning/benchmarks/strategies/lexical-postgres/1.0.0/decisions",
        json={
            "decision": "approve",
            "benchmark_run_id": run.json()["item"]["id"],
            "reason": "Ручной список ранжирования не является доказательством исполнения.",
        },
    )
    assert approval.status_code == 409
    assert approval.json()["detail"] == (
        "Strategy governance requires fully verified server-side retrieval benchmark evidence"
    )
    activation = client.post(
        "/v1/learning/benchmarks/strategies/lexical-postgres/1.0.0/activate",
        json={
            "benchmark_run_id": run.json()["item"]["id"],
            "reason": "Ручное ранжирование не может активировать стратегию.",
        },
    )
    assert activation.status_code == 409
    assert activation.json()["detail"] == (
        "Activation requires fully verified server-side benchmark evidence"
    )

def test_postgres_learning_retrieval_matches_russian_inflected_forms():
    with main.learning_connection() as conn:
        conn.execute(
            """
            INSERT INTO omnia_learning_lessons(category, lesson, evidence)
            VALUES (%s, %s, %s)
            """,
            (
                "collectibles",
                "Редкая монета коллекционера",
                "Сохранять сведения о редкой монете и её происхождении.",
            ),
        )

    results = main.retrieve_relevant_learning_lessons("редкими монетами", limit=5)

    assert results
    assert results[0]["category"] == "collectibles"
    assert "Редкая монета" in results[0]["lesson"]

def test_postgres_learning_retrieval_matches_english_inflected_forms():
    with main.learning_connection() as conn:
        conn.execute(
            """
            INSERT INTO omnia_learning_lessons(category, lesson, evidence)
            VALUES (%s, %s, %s)
            """,
            (
                "science",
                "Optical calibration procedure",
                "Use a verified calibration procedure for each instrument.",
            ),
        )

    results = main.retrieve_relevant_learning_lessons("calibrations procedures", limit=5)

    assert results
    assert results[0]["category"] == "science"
    assert "calibration" in results[0]["lesson"].casefold()



def test_schema_readiness_cache_recovers_after_transaction_rollback():
    schema_name = "omnia_schema_rollback_test"
    learning_benchmark_api._schema_ready = False
    learning_strategy_api._schema_ready = False
    learning_strategy_api._run_link_ready = False
    learning_benchmark_api._decision_schema_ready = False
    learning_benchmark_api._activation_schema_ready = False

    with main.learning_connection() as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {schema_name} CASCADE")
        conn.execute(f"CREATE SCHEMA {schema_name}")

    with pytest.raises(RuntimeError, match="force schema transaction rollback"):
        with main.learning_connection() as conn:
            conn.execute(f"SET search_path TO {schema_name}")
            learning_benchmark_api.ensure_benchmark_schema(conn)
            learning_strategy_api.ensure_strategy_schema(conn)
            learning_strategy_api.ensure_strategy_run_link(conn)
            learning_benchmark_api.ensure_strategy_decision_schema(conn)
            learning_benchmark_api.ensure_strategy_activation_schema(conn)
            raise RuntimeError("force schema transaction rollback")

    # The process-local flags were set during the failed transaction, but none
    # of the DDL should be visible from a new transaction.
    with main.learning_connection() as conn:
        conn.execute(f"SET search_path TO {schema_name}")
        assert conn.execute(
            "SELECT to_regclass('omnia_learning_benchmark_datasets') AS relation"
        ).fetchone()["relation"] is None
        learning_benchmark_api.ensure_benchmark_schema(conn)
        learning_strategy_api.ensure_strategy_schema(conn)
        learning_strategy_api.ensure_strategy_run_link(conn)
        learning_benchmark_api.ensure_strategy_decision_schema(conn)
        learning_benchmark_api.ensure_strategy_activation_schema(conn)

    with main.learning_connection() as conn:
        conn.execute(f"SET search_path TO {schema_name}")
        for relation in (
            "omnia_learning_benchmark_datasets",
            "omnia_learning_benchmark_runs",
            "omnia_learning_benchmark_strategies",
            "omnia_learning_strategy_decisions",
            "omnia_learning_strategy_activation_state",
            "omnia_learning_strategy_activation_events",
            "idx_omnia_learning_benchmark_runs_strategy",
        ):
            assert conn.execute(
                "SELECT to_regclass(%s) AS relation", (relation,)
            ).fetchone()["relation"] is not None
        conn.execute(f"DROP SCHEMA {schema_name} CASCADE")

    learning_benchmark_api._schema_ready = False
    learning_strategy_api._schema_ready = False
    learning_strategy_api._run_link_ready = False
    learning_benchmark_api._decision_schema_ready = False
    learning_benchmark_api._activation_schema_ready = False


def test_active_strategy_loader_rejects_rollback_event_with_nonnull_target():
    client = TestClient(main.app)
    dataset = client.post(
        "/v1/learning/benchmarks/datasets", json={"dataset": sample_dataset()}
    ).json()["item"]
    strategy = client.post(
        "/v1/learning/benchmarks/strategies", json={"manifest": sample_strategy()}
    ).json()["item"]
    run = client.post(
        "/v1/learning/benchmarks/runs",
        json={
            "dataset_id": dataset["dataset_id"],
            "dataset_fingerprint": dataset["fingerprint"],
            "strategy_id": "lexical-postgres",
            "strategy_version": "1.0.0",
            "baseline_by_query": {"q-001": [11], "q-002": [22]},
            "candidate_by_query": {"q-001": [11], "q-002": [22]},
        },
    ).json()["item"]

    with main.learning_connection() as conn:
        conn.execute(
            """
            INSERT INTO omnia_learning_strategy_decisions
                (strategy_row_id, benchmark_run_id, decision, reason)
            VALUES (%s, %s, 'approve', 'Valid approval for integrity test')
            """,
            (strategy["id"], run["id"]),
        )
        conn.execute(
            """
            INSERT INTO omnia_learning_strategy_activation_state
                (singleton_id, strategy_row_id, benchmark_run_id, generation)
            VALUES (1, %s, %s, 1)
            """,
            (strategy["id"], run["id"]),
        )
        conn.execute(
            """
            INSERT INTO omnia_learning_strategy_activation_events
                (action, to_strategy_row_id, to_benchmark_run_id, reason)
            VALUES ('rollback', %s, %s, 'Forged rollback event with active target')
            """,
            (strategy["id"], run["id"]),
        )

    with main.learning_connection() as conn:
        assert learning_benchmark_api.load_active_learning_strategy_manifest(conn) is None
