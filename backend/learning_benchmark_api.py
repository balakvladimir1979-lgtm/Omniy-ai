"""Creator-controlled API and durable storage for offline retrieval benchmarks."""
from __future__ import annotations

import hashlib
import json
from threading import Lock
from typing import Annotated, Callable, Literal

from fastapi import APIRouter, Depends, HTTPException, Path
from pydantic import BaseModel, Field, FiniteFloat, StrictInt, model_validator

from learning_benchmark import compare_ranking_sets
from learning_benchmark_dataset import load_benchmark_dataset
from learning_strategy_manifest import load_learning_strategy_manifest
from learning_strategy_api import ensure_strategy_schema, ensure_strategy_run_link


MAX_POSTGRES_BIGINT = 9_223_372_036_854_775_807
MIN_GOVERNANCE_BENCHMARK_QUERIES = 5
PositiveRankId = Annotated[StrictInt, Field(gt=0, le=MAX_POSTGRES_BIGINT)]
RankingList = Annotated[list[PositiveRankId], Field(max_length=10000)]


_schema_lock = Lock()
_schema_ready = False
_decision_schema_ready = False
_activation_schema_ready = False


def _schema_objects_exist(conn, relations: tuple[str, ...]) -> bool:
    """Check committed schema state instead of trusting a process-local cache."""
    query = "SELECT (" + " AND ".join(
        "to_regclass(%s) IS NOT NULL" for _ in relations
    ) + ") AS schema_objects_exist"
    row = conn.execute(query, relations).fetchone()
    if not row:
        return False
    try:
        return bool(row["schema_objects_exist"])
    except (KeyError, TypeError):
        return bool(row[0])


def _fingerprint_json(value: object) -> str:
    canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def ensure_benchmark_schema(conn) -> None:
    """Create benchmark history tables once per process, safely across workers."""
    global _schema_ready
    if _schema_ready and _schema_objects_exist(
        conn, ("omnia_learning_benchmark_datasets", "omnia_learning_benchmark_runs")
    ):
        return
    with _schema_lock:
        if _schema_ready and _schema_objects_exist(
            conn, ("omnia_learning_benchmark_datasets", "omnia_learning_benchmark_runs")
        ):
            return
        _schema_ready = False
        conn.execute("SELECT pg_advisory_xact_lock(1330790734, 4)")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS omnia_learning_benchmark_datasets (
                id BIGSERIAL PRIMARY KEY,
                dataset_id TEXT NOT NULL,
                schema_version INTEGER NOT NULL CHECK (schema_version = 1),
                fingerprint CHAR(64) NOT NULL CHECK (fingerprint ~ '^[0-9a-f]{64}$'),
                content JSONB NOT NULL,
                created_by TEXT NOT NULL DEFAULT 'creator',
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                UNIQUE (dataset_id, fingerprint)
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_omnia_learning_benchmark_datasets_recent
            ON omnia_learning_benchmark_datasets(id DESC)
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS omnia_learning_benchmark_runs (
                id BIGSERIAL PRIMARY KEY,
                dataset_row_id BIGINT NOT NULL REFERENCES omnia_learning_benchmark_datasets(id) ON DELETE RESTRICT,
                strategy_id TEXT NOT NULL,
                strategy_version TEXT NOT NULL,
                k INTEGER NOT NULL CHECK (k BETWEEN 1 AND 100),
                max_regression DOUBLE PRECISION NOT NULL CHECK (max_regression BETWEEN 0 AND 1),
                result JSONB NOT NULL,
                result_fingerprint CHAR(64) CHECK (result_fingerprint IS NULL OR result_fingerprint ~ '^[0-9a-f]{64}$'),
                passed BOOLEAN NOT NULL,
                created_by TEXT NOT NULL DEFAULT 'creator',
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)
        conn.execute("""
            ALTER TABLE omnia_learning_benchmark_runs
            ADD COLUMN IF NOT EXISTS result_fingerprint CHAR(64)
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_omnia_learning_benchmark_runs_recent
            ON omnia_learning_benchmark_runs(id DESC)
        """)
        conn.execute("""
            CREATE OR REPLACE FUNCTION omnia_reject_benchmark_record_mutation()
            RETURNS trigger LANGUAGE plpgsql AS $$
            BEGIN
                RAISE EXCEPTION 'benchmark datasets and runs are immutable';
            END;
            $$
        """)
        for table_name, trigger_name in (
            ("omnia_learning_benchmark_datasets", "omnia_learning_dataset_immutable"),
            ("omnia_learning_benchmark_runs", "omnia_learning_run_immutable"),
        ):
            conn.execute(f"DROP TRIGGER IF EXISTS {trigger_name} ON {table_name}")
            conn.execute(
                f"CREATE TRIGGER {trigger_name} BEFORE UPDATE OR DELETE OR TRUNCATE "
                f"ON {table_name} FOR EACH STATEMENT "
                "EXECUTE FUNCTION omnia_reject_benchmark_record_mutation()"
            )
        _schema_ready = True


class BenchmarkDatasetWrite(BaseModel):
    dataset: dict[str, object]


class BenchmarkRunWrite(BaseModel):
    dataset_id: str = Field(min_length=1, max_length=120)
    dataset_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    strategy_id: str = Field(min_length=1, max_length=120)
    strategy_version: str = Field(min_length=1, max_length=120)
    baseline_by_query: dict[str, RankingList] = Field(max_length=1000)
    candidate_by_query: dict[str, RankingList] = Field(max_length=1000)
    k: StrictInt = Field(default=10, ge=1, le=100)
    max_regression: FiniteFloat = Field(default=0.0, ge=0.0, le=1.0)

    @model_validator(mode="before")
    @classmethod
    def reject_non_numeric_regression_tolerance(cls, value):
        if isinstance(value, dict) and "max_regression" in value:
            tolerance = value["max_regression"]
            if not isinstance(tolerance, (int, float)) or isinstance(tolerance, bool):
                raise ValueError("max_regression must be a JSON number, not a string or boolean")
        return value

    @model_validator(mode="after")
    def validate_strategy_identity(self):
        self.dataset_id = self.dataset_id.strip()
        self.strategy_id = self.strategy_id.strip()
        self.strategy_version = self.strategy_version.strip()
        if not self.dataset_id or not self.strategy_id or not self.strategy_version:
            raise ValueError("dataset and strategy identifiers must not be blank")
        for field_name, rankings in (
            ("baseline_by_query", self.baseline_by_query),
            ("candidate_by_query", self.candidate_by_query),
        ):
            if any(not query_id.strip() or len(query_id) > 120 for query_id in rankings):
                raise ValueError(f"{field_name} query IDs must contain 1 to 120 non-whitespace characters")
            total_ids = sum(len(ids) for ids in rankings.values())
            if total_ids > 100_000:
                raise ValueError(f"{field_name} cannot contain more than 100000 ranking IDs in total")
        return self

class StrategyActivationWrite(BaseModel):
    benchmark_run_id: PositiveRankId
    reason: str = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def normalize_reason(self):
        self.reason = self.reason.strip()
        if not self.reason:
            raise ValueError("reason must not be blank")
        return self


class StrategyRollbackWrite(BaseModel):
    reason: str = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def normalize_reason(self):
        self.reason = self.reason.strip()
        if not self.reason:
            raise ValueError("reason must not be blank")
        return self


class StrategyDecisionWrite(BaseModel):
    decision: Literal["approve", "reject", "revoke"]
    benchmark_run_id: PositiveRankId
    reason: str = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def normalize_reason(self):
        self.reason = self.reason.strip()
        if not self.reason:
            raise ValueError("reason must not be blank")
        return self


def ensure_strategy_decision_schema(conn) -> None:
    """Create an append-only creator decision log after strategy/run tables exist."""
    global _decision_schema_ready
    if _decision_schema_ready and _schema_objects_exist(
        conn, ("omnia_learning_strategy_decisions",)
    ):
        return
    with _schema_lock:
        if _decision_schema_ready and _schema_objects_exist(
            conn, ("omnia_learning_strategy_decisions",)
        ):
            return
        _decision_schema_ready = False
        conn.execute("SELECT pg_advisory_xact_lock(1330790734, 7)")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS omnia_learning_strategy_decisions (
                id BIGSERIAL PRIMARY KEY,
                strategy_row_id BIGINT NOT NULL
                    REFERENCES omnia_learning_benchmark_strategies(id) ON DELETE RESTRICT,
                benchmark_run_id BIGINT NOT NULL
                    REFERENCES omnia_learning_benchmark_runs(id) ON DELETE RESTRICT,
                decision TEXT NOT NULL CHECK (decision IN ('approve', 'reject', 'revoke')),
                reason TEXT NOT NULL CHECK (length(reason) BETWEEN 1 AND 500),
                created_by TEXT NOT NULL DEFAULT 'creator',
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_omnia_learning_strategy_decisions_recent
            ON omnia_learning_strategy_decisions(strategy_row_id, id DESC)
        """)
        conn.execute("""
            CREATE OR REPLACE FUNCTION omnia_reject_strategy_decision_mutation()
            RETURNS trigger LANGUAGE plpgsql AS $$
            BEGIN
                RAISE EXCEPTION 'strategy governance decisions are immutable';
            END;
            $$
        """)
        conn.execute("""
            DROP TRIGGER IF EXISTS omnia_learning_strategy_decisions_immutable
            ON omnia_learning_strategy_decisions
        """)
        conn.execute("""
            CREATE TRIGGER omnia_learning_strategy_decisions_immutable
            BEFORE UPDATE OR DELETE OR TRUNCATE
            ON omnia_learning_strategy_decisions
            FOR EACH STATEMENT
            EXECUTE FUNCTION omnia_reject_strategy_decision_mutation()
        """)
        _decision_schema_ready = True


class BenchmarkRetrievalRunWrite(BaseModel):
    dataset_id: str = Field(min_length=1, max_length=120)
    dataset_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    baseline_strategy_id: str = Field(min_length=1, max_length=120)
    baseline_strategy_version: str = Field(min_length=1, max_length=120)
    candidate_strategy_id: str = Field(min_length=1, max_length=120)
    candidate_strategy_version: str = Field(min_length=1, max_length=120)
    k: StrictInt = Field(default=10, ge=1, le=100)
    max_regression: FiniteFloat = Field(default=0.0, ge=0.0, le=1.0)

    @model_validator(mode="before")
    @classmethod
    def reject_non_numeric_regression_tolerance(cls, value):
        if isinstance(value, dict) and "max_regression" in value:
            tolerance = value["max_regression"]
            if not isinstance(tolerance, (int, float)) or isinstance(tolerance, bool):
                raise ValueError("max_regression must be a JSON number, not a string or boolean")
        return value

    @model_validator(mode="after")
    def validate_identities(self):
        for name in (
            "dataset_id", "baseline_strategy_id", "baseline_strategy_version",
            "candidate_strategy_id", "candidate_strategy_version",
        ):
            value = getattr(self, name).strip()
            if not value:
                raise ValueError(f"{name} must not be blank")
            setattr(self, name, value)
        if (
            self.baseline_strategy_id == self.candidate_strategy_id
            and self.baseline_strategy_version == self.candidate_strategy_version
        ):
            raise ValueError("baseline and candidate strategy versions must be different")
        return self


def ensure_strategy_activation_schema(conn) -> None:
    """Create a singleton active pointer and an immutable activation/rollback journal."""
    global _activation_schema_ready
    if _activation_schema_ready and _schema_objects_exist(
        conn, ("omnia_learning_strategy_activation_state", "omnia_learning_strategy_activation_events")
    ):
        return
    with _schema_lock:
        if _activation_schema_ready and _schema_objects_exist(
            conn, ("omnia_learning_strategy_activation_state", "omnia_learning_strategy_activation_events")
        ):
            return
        _activation_schema_ready = False
        conn.execute("SELECT pg_advisory_xact_lock(1330790734, 8)")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS omnia_learning_strategy_activation_state (
                singleton_id SMALLINT PRIMARY KEY CHECK (singleton_id = 1),
                strategy_row_id BIGINT
                    REFERENCES omnia_learning_benchmark_strategies(id) ON DELETE RESTRICT,
                benchmark_run_id BIGINT
                    REFERENCES omnia_learning_benchmark_runs(id) ON DELETE RESTRICT,
                generation BIGINT NOT NULL DEFAULT 0 CHECK (generation >= 0),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                CHECK ((strategy_row_id IS NULL) = (benchmark_run_id IS NULL))
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS omnia_learning_strategy_activation_events (
                id BIGSERIAL PRIMARY KEY,
                action TEXT NOT NULL CHECK (action IN ('activate', 'rollback')),
                from_strategy_row_id BIGINT
                    REFERENCES omnia_learning_benchmark_strategies(id) ON DELETE RESTRICT,
                from_benchmark_run_id BIGINT
                    REFERENCES omnia_learning_benchmark_runs(id) ON DELETE RESTRICT,
                to_strategy_row_id BIGINT
                    REFERENCES omnia_learning_benchmark_strategies(id) ON DELETE RESTRICT,
                to_benchmark_run_id BIGINT
                    REFERENCES omnia_learning_benchmark_runs(id) ON DELETE RESTRICT,
                reason TEXT NOT NULL CHECK (length(reason) BETWEEN 1 AND 500),
                created_by TEXT NOT NULL DEFAULT 'creator',
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                CHECK ((from_strategy_row_id IS NULL) = (from_benchmark_run_id IS NULL)),
                CHECK ((to_strategy_row_id IS NULL) = (to_benchmark_run_id IS NULL))
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_omnia_learning_strategy_activation_events_recent
            ON omnia_learning_strategy_activation_events(id DESC)
        """)
        conn.execute("""
            CREATE OR REPLACE FUNCTION omnia_reject_strategy_activation_event_mutation()
            RETURNS trigger LANGUAGE plpgsql AS $$
            BEGIN
                RAISE EXCEPTION 'strategy activation events are immutable';
            END;
            $$
        """)
        conn.execute("""
            DROP TRIGGER IF EXISTS omnia_learning_strategy_activation_events_immutable
            ON omnia_learning_strategy_activation_events
        """)
        conn.execute("""
            CREATE TRIGGER omnia_learning_strategy_activation_events_immutable
            BEFORE UPDATE OR DELETE OR TRUNCATE
            ON omnia_learning_strategy_activation_events
            FOR EACH STATEMENT
            EXECUTE FUNCTION omnia_reject_strategy_activation_event_mutation()
        """)
        _activation_schema_ready = True


def load_active_learning_strategy_manifest(conn) -> dict[str, object] | None:
    """Return only a currently approved, journal-matched strategy; otherwise use defaults."""
    ensure_benchmark_schema(conn)
    ensure_strategy_schema(conn)
    ensure_strategy_run_link(conn)
    ensure_strategy_decision_schema(conn)
    ensure_strategy_activation_schema(conn)
    state_result = conn.execute(
        """
        SELECT strategy_row_id, benchmark_run_id, generation
        FROM omnia_learning_strategy_activation_state
        WHERE singleton_id = 1
        """
    )
    # Lightweight test doubles used by isolated unit tests may expose fetchall only.
    if not hasattr(state_result, "fetchone"):
        return None
    state = state_result.fetchone()
    if not state or state["strategy_row_id"] is None:
        return None
    event = conn.execute(
        """
        SELECT action, to_strategy_row_id, to_benchmark_run_id
        FROM omnia_learning_strategy_activation_events
        ORDER BY id DESC LIMIT 1
        """
    ).fetchone()
    if (
        not event
        or event["action"] != "activate"
        or event["to_strategy_row_id"] != state["strategy_row_id"]
        or event["to_benchmark_run_id"] != state["benchmark_run_id"]
    ):
        return None
    decision = conn.execute(
        """
        SELECT decision, benchmark_run_id
        FROM omnia_learning_strategy_decisions
        WHERE strategy_row_id = %s
        ORDER BY id DESC LIMIT 1
        """,
        (state["strategy_row_id"],),
    ).fetchone()
    if (
        not decision
        or decision["decision"] != "approve"
        or decision["benchmark_run_id"] != state["benchmark_run_id"]
    ):
        return None
    row = conn.execute(
        """
        SELECT strategy_id, version, fingerprint, manifest
        FROM omnia_learning_benchmark_strategies
        WHERE id = %s
        """,
        (state["strategy_row_id"],),
    ).fetchone()
    if not row:
        return None
    try:
        manifest = load_learning_strategy_manifest(row["manifest"])
    except (TypeError, ValueError) as exc:
        raise ValueError("active strategy manifest failed integrity validation") from exc
    if (
        manifest["fingerprint"] != row["fingerprint"].strip()
        or manifest["strategy_id"] != row["strategy_id"]
        or manifest["version"] != row["version"]
    ):
        raise ValueError("active strategy fingerprint or identity mismatch")
    return manifest


def require_minimum_governance_query_coverage(verified_run: dict[str, object]) -> int:
    """Require a small multi-query floor before benchmark evidence can govern live strategy."""
    dataset = verified_run.get("dataset")
    content = dataset.get("content") if isinstance(dataset, dict) else None
    cases = content.get("cases") if isinstance(content, dict) else None
    if not isinstance(cases, list) or len(cases) < MIN_GOVERNANCE_BENCHMARK_QUERIES:
        raise HTTPException(
            status_code=409,
            detail=(
                "Strategy governance requires at least "
                f"{MIN_GOVERNANCE_BENCHMARK_QUERIES} verified benchmark queries"
            ),
        )
    return len(cases)


def build_learning_benchmark_router(
    connection_factory: Callable,
    creator_dependency: Callable,
    retrieval_callable: Callable | None = None,
) -> APIRouter:
    router = APIRouter()

    @router.post("/v1/learning/benchmarks/datasets")
    def create_dataset(
        request: BenchmarkDatasetWrite,
        _: None = Depends(creator_dependency),
    ) -> dict[str, object]:
        try:
            dataset = load_benchmark_dataset(request.dataset)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        content = json.dumps(dataset, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        with connection_factory() as conn:
            ensure_benchmark_schema(conn)
            conn.execute(
                """
                INSERT INTO omnia_learning_benchmark_datasets
                    (dataset_id, schema_version, fingerprint, content)
                VALUES (%s, %s, %s, %s::jsonb)
                ON CONFLICT (dataset_id, fingerprint) DO NOTHING
                """,
                (dataset["dataset_id"], dataset["schema_version"], dataset["fingerprint"], content),
            )
            row = conn.execute(
                """
                SELECT id, dataset_id, schema_version, fingerprint, created_at
                FROM omnia_learning_benchmark_datasets
                WHERE dataset_id = %s AND fingerprint = %s
                """,
                (dataset["dataset_id"], dataset["fingerprint"]),
            ).fetchone()
        return {"item": {**row, "created_at": row["created_at"].isoformat()}}

    @router.get("/v1/learning/benchmarks/datasets")
    def list_datasets(
        _: None = Depends(creator_dependency),
    ) -> dict[str, object]:
        with connection_factory() as conn:
            ensure_benchmark_schema(conn)
            rows = conn.execute(
                """
                SELECT id, dataset_id, schema_version, fingerprint, created_at
                FROM omnia_learning_benchmark_datasets ORDER BY id DESC LIMIT 100
                """
            ).fetchall()
        return {"items": [{**row, "created_at": row["created_at"].isoformat()} for row in rows]}

    def persist_run(
        request: BenchmarkRunWrite,
        execution_metadata: dict[str, object] | None = None,
    ) -> dict[str, object]:
        with connection_factory() as conn:
            ensure_benchmark_schema(conn)
            ensure_strategy_schema(conn)
            ensure_strategy_run_link(conn)
            dataset_row = conn.execute(
                """
                SELECT id, content FROM omnia_learning_benchmark_datasets
                WHERE dataset_id = %s AND fingerprint = %s
                """,
                (request.dataset_id, request.dataset_fingerprint),
            ).fetchone()
            if not dataset_row:
                raise HTTPException(status_code=404, detail="Benchmark dataset version not found")
            strategy_row = conn.execute(
                """
                SELECT id, fingerprint FROM omnia_learning_benchmark_strategies
                WHERE strategy_id = %s AND version = %s
                """,
                (request.strategy_id, request.strategy_version),
            ).fetchone()
            if not strategy_row:
                raise HTTPException(status_code=404, detail="Benchmark strategy version is not registered")
            dataset = dataset_row["content"]
            relevant_by_query = {
                case["query_id"]: case["relevant_ids"] for case in dataset["cases"]
            }
            try:
                result = compare_ranking_sets(
                    relevant_by_query,
                    request.baseline_by_query,
                    request.candidate_by_query,
                    k=request.k,
                    max_regression=request.max_regression,
                )
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

            if execution_metadata is not None:
                baseline = execution_metadata["baseline_strategy"]
                candidate = execution_metadata["candidate_strategy"]
                baseline_row = conn.execute(
                    """
                    SELECT fingerprint FROM omnia_learning_benchmark_strategies
                    WHERE strategy_id = %s AND version = %s
                    """,
                    (baseline["strategy_id"], baseline["version"]),
                ).fetchone()
                if not baseline_row:
                    raise HTTPException(status_code=404, detail="Baseline strategy version is not registered")
                if (
                    baseline_row["fingerprint"].strip() != baseline["fingerprint"]
                    or strategy_row["fingerprint"].strip() != candidate["fingerprint"]
                ):
                    raise HTTPException(status_code=409, detail="Strategy manifest changed during benchmark execution")
                result["execution"] = execution_metadata

            serialized_result = json.dumps(
                result, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            )
            result_fingerprint = _fingerprint_json(result)
            row = conn.execute(
                """
                INSERT INTO omnia_learning_benchmark_runs
                    (dataset_row_id, strategy_row_id, strategy_id, strategy_version, k,
                     max_regression, result, result_fingerprint, passed)
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s)
                RETURNING id, strategy_id, strategy_version, k, passed, created_at
                """,
                (
                    dataset_row["id"], strategy_row["id"], request.strategy_id, request.strategy_version,
                    request.k, request.max_regression, serialized_result, result_fingerprint, result["passed"],
                ),
            ).fetchone()
        return {
            "item": {**row, "created_at": row["created_at"].isoformat()},
            "result": result,
            "activation_policy": "benchmark_only_creator_approval_and_separate_versioned_deployment",
            "strategy_fingerprint": strategy_row["fingerprint"].strip(),
            "result_fingerprint": result_fingerprint,
        }

    @router.post("/v1/learning/benchmarks/runs")
    def create_run(
        request: BenchmarkRunWrite,
        _: None = Depends(creator_dependency),
    ) -> dict[str, object]:
        return persist_run(request)

    @router.post("/v1/learning/benchmarks/retrieval-runs")
    def execute_retrieval_run(
        request: BenchmarkRetrievalRunWrite,
        _: None = Depends(creator_dependency),
    ) -> dict[str, object]:
        if retrieval_callable is None:
            raise HTTPException(status_code=503, detail="Server-side retrieval benchmark execution is unavailable")

        with connection_factory() as conn:
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            ensure_benchmark_schema(conn)
            ensure_strategy_schema(conn)
            dataset_row = conn.execute(
                """
                SELECT dataset_id, schema_version, fingerprint, content
                FROM omnia_learning_benchmark_datasets
                WHERE dataset_id = %s AND fingerprint = %s
                """,
                (request.dataset_id, request.dataset_fingerprint),
            ).fetchone()
            if not dataset_row:
                raise HTTPException(status_code=404, detail="Benchmark dataset version not found")
            try:
                stored_dataset = dataset_row["content"]
                dataset = load_benchmark_dataset({
                    key: value for key, value in stored_dataset.items()
                    if key != "fingerprint"
                })
            except (AttributeError, TypeError, ValueError) as exc:
                raise HTTPException(status_code=500, detail="Stored benchmark dataset failed integrity validation") from exc
            if (
                dataset["fingerprint"] != dataset_row["fingerprint"].strip()
                or stored_dataset.get("fingerprint") != dataset_row["fingerprint"].strip()
                or dataset["dataset_id"] != dataset_row["dataset_id"]
                or dataset["schema_version"] != dataset_row["schema_version"]
            ):
                raise HTTPException(status_code=500, detail="Stored benchmark dataset integrity mismatch")

            strategy_rows = {}
            for role, strategy_id, version in (
                ("baseline", request.baseline_strategy_id, request.baseline_strategy_version),
                ("candidate", request.candidate_strategy_id, request.candidate_strategy_version),
            ):
                row = conn.execute(
                    """
                    SELECT strategy_id, version, fingerprint, manifest
                    FROM omnia_learning_benchmark_strategies
                    WHERE strategy_id = %s AND version = %s
                    """,
                    (strategy_id, version),
                ).fetchone()
                if not row:
                    raise HTTPException(status_code=404, detail=f"{role.title()} strategy version is not registered")
                try:
                    manifest = load_learning_strategy_manifest(row["manifest"])
                except (TypeError, ValueError) as exc:
                    raise HTTPException(status_code=500, detail=f"Stored {role} strategy manifest is invalid") from exc
                if (
                    manifest["fingerprint"] != row["fingerprint"].strip()
                    or manifest["strategy_id"] != row["strategy_id"]
                    or manifest["version"] != row["version"]
                ):
                    raise HTTPException(status_code=500, detail=f"Stored {role} strategy integrity mismatch")
                strategy_rows[role] = manifest

            rankings = {}
            for role in ("baseline", "candidate"):
                manifest = strategy_rows[role]
                manifest_payload = {
                    key: value for key, value in manifest.items()
                    if key != "fingerprint"
                }
                ranked_by_query = {}
                for case in dataset["cases"]:
                    try:
                        retrieved = retrieval_callable(
                            case["query"],
                            manifest["parameters"]["result_limit"],
                            manifest_payload,
                            connection=conn,
                        )
                    except (TypeError, ValueError) as exc:
                        raise HTTPException(status_code=422, detail=f"Retrieval execution failed for {case['query_id']}") from exc
                    if not isinstance(retrieved, list):
                        raise HTTPException(status_code=500, detail="Retrieval engine returned an invalid result")
                    ids = []
                    seen = set()
                    for item in retrieved:
                        if not isinstance(item, dict):
                            raise HTTPException(status_code=500, detail="Retrieval engine returned an invalid result item")
                        lesson_id = item.get("id")
                        if not isinstance(lesson_id, int) or isinstance(lesson_id, bool) or lesson_id <= 0:
                            raise HTTPException(status_code=500, detail="Retrieval engine returned an invalid lesson ID")
                        if lesson_id not in seen:
                            seen.add(lesson_id)
                            ids.append(lesson_id)
                        if len(ids) >= manifest["parameters"]["result_limit"]:
                            break
                    ranked_by_query[case["query_id"]] = ids
                rankings[role] = ranked_by_query

        execution_metadata = {
            "mode": "server_side_retrieval",
            "baseline_strategy": {
                "strategy_id": request.baseline_strategy_id,
                "version": request.baseline_strategy_version,
                "fingerprint": strategy_rows["baseline"]["fingerprint"],
            },
            "candidate_strategy": {
                "strategy_id": request.candidate_strategy_id,
                "version": request.candidate_strategy_version,
                "fingerprint": strategy_rows["candidate"]["fingerprint"],
            },
            "baseline_by_query": rankings["baseline"],
            "candidate_by_query": rankings["candidate"],
        }
        run_request = BenchmarkRunWrite(
            dataset_id=request.dataset_id,
            dataset_fingerprint=request.dataset_fingerprint,
            strategy_id=request.candidate_strategy_id,
            strategy_version=request.candidate_strategy_version,
            baseline_by_query=rankings["baseline"],
            candidate_by_query=rankings["candidate"],
            k=request.k,
            max_regression=request.max_regression,
        )
        return persist_run(run_request, execution_metadata)

    @router.get("/v1/learning/benchmarks/runs")
    def list_runs(
        _: None = Depends(creator_dependency),
    ) -> dict[str, object]:
        with connection_factory() as conn:
            ensure_benchmark_schema(conn)
            ensure_strategy_schema(conn)
            ensure_strategy_run_link(conn)
            rows = conn.execute(
                """
                SELECT r.id, d.dataset_id, d.fingerprint AS dataset_fingerprint,
                       r.strategy_id, r.strategy_version, s.fingerprint AS strategy_fingerprint,
                       r.k, r.passed, r.result, r.result_fingerprint, r.created_at
                FROM omnia_learning_benchmark_runs r
                JOIN omnia_learning_benchmark_datasets d ON d.id = r.dataset_row_id
                LEFT JOIN omnia_learning_benchmark_strategies s ON s.id = r.strategy_row_id
                ORDER BY r.id DESC LIMIT 100
                """
            ).fetchall()
        return {"items": [
            {**row,
             "strategy_fingerprint": row["strategy_fingerprint"].strip() if row["strategy_fingerprint"] else None,
             "result_fingerprint": row["result_fingerprint"].strip() if row["result_fingerprint"] else None,
             "created_at": row["created_at"].isoformat()}
            for row in rows
        ]}

    @router.get("/v1/learning/benchmarks/runs/{run_id}")
    def get_run(
        run_id: int = Path(gt=0, le=MAX_POSTGRES_BIGINT),
        _: None = Depends(creator_dependency),
    ) -> dict[str, object]:
        """Return a complete benchmark record and verify its immutable inputs."""
        with connection_factory() as conn:
            ensure_benchmark_schema(conn)
            ensure_strategy_schema(conn)
            ensure_strategy_run_link(conn)
            row = conn.execute(
                """
                SELECT
                    r.id, r.strategy_id, r.strategy_version, r.k, r.max_regression,
                    r.passed, r.result, r.result_fingerprint, r.created_at,
                    d.dataset_id, d.schema_version AS dataset_schema_version,
                    d.fingerprint AS dataset_fingerprint, d.content AS dataset_content,
                    s.fingerprint AS strategy_fingerprint, s.manifest AS strategy_manifest
                FROM omnia_learning_benchmark_runs r
                JOIN omnia_learning_benchmark_datasets d ON d.id = r.dataset_row_id
                LEFT JOIN omnia_learning_benchmark_strategies s ON s.id = r.strategy_row_id
                WHERE r.id = %s
                """,
                (run_id,),
            ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Benchmark run not found")

        stored_dataset = row["dataset_content"]
        try:
            dataset_payload = {
                key: value for key, value in stored_dataset.items()
                if key != "fingerprint"
            }
            verified_dataset = load_benchmark_dataset(dataset_payload)
        except (AttributeError, TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=500, detail="Stored benchmark dataset failed integrity validation"
            ) from exc
        stored_dataset_fingerprint = row["dataset_fingerprint"].strip()
        if (
            verified_dataset["fingerprint"] != stored_dataset_fingerprint
            or stored_dataset.get("fingerprint") != stored_dataset_fingerprint
            or verified_dataset["dataset_id"] != row["dataset_id"]
            or verified_dataset["schema_version"] != row["dataset_schema_version"]
        ):
            raise HTTPException(
                status_code=500, detail="Stored benchmark dataset fingerprint or identity mismatch"
            )

        strategy = None
        strategy_verified = None
        if row["strategy_manifest"] is not None:
            try:
                verified_strategy = load_learning_strategy_manifest(row["strategy_manifest"])
            except (TypeError, ValueError) as exc:
                raise HTTPException(
                    status_code=500, detail="Stored strategy manifest failed integrity validation"
                ) from exc
            stored_strategy_fingerprint = (
                row["strategy_fingerprint"].strip() if row["strategy_fingerprint"] else None
            )
            if (
                verified_strategy["fingerprint"] != stored_strategy_fingerprint
                or verified_strategy["strategy_id"] != row["strategy_id"]
                or verified_strategy["version"] != row["strategy_version"]
            ):
                raise HTTPException(
                    status_code=500, detail="Stored strategy manifest fingerprint or identity mismatch"
                )
            strategy_verified = True
            strategy = verified_strategy
        elif row["strategy_fingerprint"] is not None:
            raise HTTPException(
                status_code=500, detail="Stored strategy reference is incomplete"
            )

        stored_result_fingerprint = (
            row["result_fingerprint"].strip() if row["result_fingerprint"] else None
        )
        result_verified = None
        if stored_result_fingerprint is not None:
            try:
                actual_result_fingerprint = _fingerprint_json(row["result"])
            except (TypeError, ValueError) as exc:
                raise HTTPException(
                    status_code=500, detail="Stored benchmark result cannot be fingerprinted"
                ) from exc
            if actual_result_fingerprint != stored_result_fingerprint:
                raise HTTPException(
                    status_code=500, detail="Stored benchmark result fingerprint mismatch"
                )
            result_verified = True

        execution_verified = None
        result_payload = row["result"]
        if not isinstance(result_payload, dict):
            raise HTTPException(status_code=500, detail="Stored benchmark result has an invalid shape")
        if result_payload.get("passed") is not row["passed"]:
            raise HTTPException(status_code=500, detail="Stored benchmark pass status does not match its result")
        execution = result_payload.get("execution")
        if execution is not None:
            if not isinstance(execution, dict) or execution.get("mode") != "server_side_retrieval":
                raise HTTPException(status_code=500, detail="Stored benchmark execution metadata is invalid")
            if result_verified is not True:
                raise HTTPException(status_code=500, detail="Server-side benchmark result is missing its integrity fingerprint")
            baseline_ref = execution.get("baseline_strategy")
            candidate_ref = execution.get("candidate_strategy")
            baseline_by_query = execution.get("baseline_by_query")
            candidate_by_query = execution.get("candidate_by_query")
            if (
                not isinstance(baseline_ref, dict)
                or not isinstance(candidate_ref, dict)
                or not isinstance(baseline_by_query, dict)
                or not isinstance(candidate_by_query, dict)
                or strategy is None
            ):
                raise HTTPException(status_code=500, detail="Stored benchmark execution metadata is incomplete")
            if (
                candidate_ref.get("strategy_id") != row["strategy_id"]
                or candidate_ref.get("version") != row["strategy_version"]
                or candidate_ref.get("fingerprint") != strategy["fingerprint"]
            ):
                raise HTTPException(status_code=500, detail="Stored candidate strategy reference mismatch")

            with connection_factory() as conn:
                ensure_strategy_schema(conn)
                baseline_row = conn.execute(
                    """
                    SELECT strategy_id, version, fingerprint, manifest
                    FROM omnia_learning_benchmark_strategies
                    WHERE strategy_id = %s AND version = %s
                    """,
                    (baseline_ref.get("strategy_id"), baseline_ref.get("version")),
                ).fetchone()
            if not baseline_row:
                raise HTTPException(status_code=500, detail="Stored baseline strategy reference is missing")
            try:
                baseline_manifest = load_learning_strategy_manifest(baseline_row["manifest"])
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=500, detail="Stored baseline strategy manifest is invalid") from exc
            if (
                baseline_manifest["fingerprint"] != baseline_row["fingerprint"].strip()
                or baseline_ref.get("fingerprint") != baseline_manifest["fingerprint"]
                or baseline_manifest["strategy_id"] != baseline_row["strategy_id"]
                or baseline_manifest["version"] != baseline_row["version"]
            ):
                raise HTTPException(status_code=500, detail="Stored baseline strategy fingerprint or identity mismatch")

            relevant_by_query = {
                case["query_id"]: case["relevant_ids"] for case in verified_dataset["cases"]
            }
            try:
                recomputed = compare_ranking_sets(
                    relevant_by_query,
                    baseline_by_query,
                    candidate_by_query,
                    k=row["k"],
                    max_regression=row["max_regression"],
                )
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=500, detail="Stored retrieval rankings failed validation") from exc
            recomputed["execution"] = execution
            if recomputed != result_payload:
                raise HTTPException(status_code=500, detail="Stored benchmark metrics do not match recorded retrieval rankings")
            execution_verified = True

        return {
            "item": {
                "id": row["id"],
                "strategy_id": row["strategy_id"],
                "strategy_version": row["strategy_version"],
                "k": row["k"],
                "max_regression": row["max_regression"],
                "passed": row["passed"],
                "result": row["result"],
                "result_fingerprint": stored_result_fingerprint,
                "created_at": row["created_at"].isoformat(),
            },
            "dataset": {
                "dataset_id": row["dataset_id"],
                "schema_version": row["dataset_schema_version"],
                "fingerprint": row["dataset_fingerprint"].strip(),
                "content": verified_dataset,
            },
            "strategy": strategy,
            "integrity": {
                "dataset_verified": True,
                "strategy_verified": strategy_verified,
                "result_verified": result_verified,
                "execution_verified": execution_verified,
                "legacy_strategy_reference": strategy_verified is None,
                "legacy_result_reference": result_verified is None,
            },
        }

    @router.post("/v1/learning/benchmarks/strategies/{strategy_id}/{version}/decisions")
    def record_strategy_decision(
        strategy_id: str,
        version: str,
        request: StrategyDecisionWrite,
        _: None = Depends(creator_dependency),
    ) -> dict[str, object]:
        strategy_id = strategy_id.strip()
        version = version.strip()
        if not strategy_id or not version:
            raise HTTPException(status_code=422, detail="strategy identity must not be blank")

        verified_run = get_run(run_id=request.benchmark_run_id, _=None)
        run_item = verified_run["item"]
        integrity = verified_run["integrity"]
        if run_item["strategy_id"] != strategy_id or run_item["strategy_version"] != version:
            raise HTTPException(status_code=409, detail="Benchmark run does not belong to this strategy version")
        if (
            integrity["dataset_verified"] is not True
            or integrity["strategy_verified"] is not True
            or integrity["result_verified"] is not True
            or integrity["execution_verified"] is not True
        ):
            raise HTTPException(
                status_code=409,
                detail="Strategy governance requires fully verified server-side retrieval benchmark evidence",
            )
        require_minimum_governance_query_coverage(verified_run)
        if request.decision == "approve" and run_item["passed"] is not True:
            raise HTTPException(
                status_code=409,
                detail="A strategy cannot be approved from a benchmark that failed its regression guard",
            )

        with connection_factory() as conn:
            ensure_benchmark_schema(conn)
            ensure_strategy_schema(conn)
            ensure_strategy_run_link(conn)
            ensure_strategy_decision_schema(conn)
            strategy_row = conn.execute(
                """
                SELECT id, fingerprint FROM omnia_learning_benchmark_strategies
                WHERE strategy_id = %s AND version = %s
                FOR UPDATE
                """,
                (strategy_id, version),
            ).fetchone()
            if not strategy_row:
                raise HTTPException(status_code=404, detail="Benchmark strategy version not found")
            if strategy_row["fingerprint"].strip() != verified_run["strategy"]["fingerprint"]:
                raise HTTPException(status_code=409, detail="Strategy fingerprint changed after benchmark verification")

            latest = conn.execute(
                """
                SELECT decision, benchmark_run_id
                FROM omnia_learning_strategy_decisions
                WHERE strategy_row_id = %s
                ORDER BY id DESC LIMIT 1
                """,
                (strategy_row["id"],),
            ).fetchone()
            current_decision = latest["decision"] if latest else None
            current_status = {
                "approve": "approved",
                "reject": "rejected",
                "revoke": "revoked",
            }.get(current_decision, "unreviewed")
            if request.decision == "approve" and current_status == "approved":
                raise HTTPException(status_code=409, detail="Strategy version is already approved")
            if request.decision == "reject" and current_status == "approved":
                raise HTTPException(status_code=409, detail="Revoke the existing approval before recording a rejection")
            if request.decision == "reject" and current_status == "rejected":
                raise HTTPException(status_code=409, detail="Strategy version is already rejected")
            if (
                request.decision == "approve"
                and current_status in {"rejected", "revoked"}
                and latest["benchmark_run_id"] == request.benchmark_run_id
            ):
                raise HTTPException(
                    status_code=409,
                    detail="A new verified benchmark run is required after rejection or revocation",
                )
            if request.decision == "revoke":
                if current_status != "approved":
                    raise HTTPException(status_code=409, detail="Only an approved strategy version can be revoked")
                if latest["benchmark_run_id"] != request.benchmark_run_id:
                    raise HTTPException(status_code=409, detail="Revocation must reference the benchmark run used for approval")

            conn.execute(
                """
                INSERT INTO omnia_learning_strategy_decisions
                    (strategy_row_id, benchmark_run_id, decision, reason)
                VALUES (%s, %s, %s, %s)
                """,
                (strategy_row["id"], request.benchmark_run_id, request.decision, request.reason),
            )
            status = {
                "approve": "approved",
                "reject": "rejected",
                "revoke": "revoked",
            }[request.decision]
            return {
                "strategy_id": strategy_id,
                "version": version,
                "status": status,
                "benchmark_run_id": request.benchmark_run_id,
                "decision": request.decision,
                "activation_policy": "creator_approval_is_audit_only_and_does_not_activate_live_retrieval",
            }

    @router.get("/v1/learning/benchmarks/strategies/{strategy_id}/{version}/decisions")
    def list_strategy_decisions(
        strategy_id: str,
        version: str,
        _: None = Depends(creator_dependency),
    ) -> dict[str, object]:
        with connection_factory() as conn:
            ensure_benchmark_schema(conn)
            ensure_strategy_schema(conn)
            ensure_strategy_run_link(conn)
            ensure_strategy_decision_schema(conn)
            strategy_row = conn.execute(
                """
                SELECT id FROM omnia_learning_benchmark_strategies
                WHERE strategy_id = %s AND version = %s
                """,
                (strategy_id.strip(), version.strip()),
            ).fetchone()
            if not strategy_row:
                raise HTTPException(status_code=404, detail="Benchmark strategy version not found")
            rows = conn.execute(
                """
                SELECT id, benchmark_run_id, decision, reason, created_by, created_at
                FROM omnia_learning_strategy_decisions
                WHERE strategy_row_id = %s
                ORDER BY id ASC
                """,
                (strategy_row["id"],),
            ).fetchall()
        items = [
            {**row, "created_at": row["created_at"].isoformat()}
            for row in rows
        ]
        latest = items[-1] if items else None
        return {
            "strategy_id": strategy_id,
            "version": version,
            "status": (
                {"approve": "approved", "reject": "rejected", "revoke": "revoked"}[latest["decision"]]
                if latest else "unreviewed"
            ),
            "items": items,
            "activation_policy": "creator_approval_is_audit_only_and_does_not_activate_live_retrieval",
        }

    @router.post("/v1/learning/benchmarks/strategies/{strategy_id}/{version}/activate")
    def activate_strategy(
        strategy_id: str,
        version: str,
        request: StrategyActivationWrite,
        _: None = Depends(creator_dependency),
    ) -> dict[str, object]:
        strategy_id = strategy_id.strip()
        version = version.strip()
        if not strategy_id or not version:
            raise HTTPException(status_code=422, detail="strategy identity must not be blank")
        verified_run = get_run(run_id=request.benchmark_run_id, _=None)
        integrity = verified_run["integrity"]
        run_item = verified_run["item"]
        if run_item["strategy_id"] != strategy_id or run_item["strategy_version"] != version:
            raise HTTPException(status_code=409, detail="Benchmark run does not belong to this strategy version")
        if run_item["passed"] is not True:
            raise HTTPException(status_code=409, detail="Only a passing benchmark can activate a strategy")
        if any(integrity[key] is not True for key in (
            "dataset_verified", "strategy_verified", "result_verified", "execution_verified"
        )):
            raise HTTPException(status_code=409, detail="Activation requires fully verified server-side benchmark evidence")
        require_minimum_governance_query_coverage(verified_run)

        with connection_factory() as conn:
            ensure_benchmark_schema(conn)
            ensure_strategy_schema(conn)
            ensure_strategy_run_link(conn)
            ensure_strategy_decision_schema(conn)
            ensure_strategy_activation_schema(conn)
            conn.execute("SELECT pg_advisory_xact_lock(1330790734, 9)")
            strategy_row = conn.execute(
                """
                SELECT id, fingerprint FROM omnia_learning_benchmark_strategies
                WHERE strategy_id = %s AND version = %s
                FOR UPDATE
                """,
                (strategy_id, version),
            ).fetchone()
            if not strategy_row:
                raise HTTPException(status_code=404, detail="Benchmark strategy version not found")
            if strategy_row["fingerprint"].strip() != verified_run["strategy"]["fingerprint"]:
                raise HTTPException(status_code=409, detail="Strategy fingerprint changed after benchmark verification")
            approval = conn.execute(
                """
                SELECT decision, benchmark_run_id
                FROM omnia_learning_strategy_decisions
                WHERE strategy_row_id = %s
                ORDER BY id DESC LIMIT 1
                """,
                (strategy_row["id"],),
            ).fetchone()
            if (
                not approval
                or approval["decision"] != "approve"
                or approval["benchmark_run_id"] != request.benchmark_run_id
            ):
                raise HTTPException(
                    status_code=409,
                    detail="Strategy activation requires a current creator approval for this exact benchmark run",
                )
            conn.execute(
                """
                INSERT INTO omnia_learning_strategy_activation_state(singleton_id)
                VALUES (1) ON CONFLICT (singleton_id) DO NOTHING
                """
            )
            state = conn.execute(
                """
                SELECT strategy_row_id, benchmark_run_id, generation
                FROM omnia_learning_strategy_activation_state
                WHERE singleton_id = 1 FOR UPDATE
                """
            ).fetchone()
            if (
                state["strategy_row_id"] == strategy_row["id"]
                and state["benchmark_run_id"] == request.benchmark_run_id
            ):
                raise HTTPException(status_code=409, detail="This strategy version is already active")
            conn.execute(
                """
                UPDATE omnia_learning_strategy_activation_state
                SET strategy_row_id = %s, benchmark_run_id = %s,
                    generation = generation + 1, updated_at = NOW()
                WHERE singleton_id = 1
                """,
                (strategy_row["id"], request.benchmark_run_id),
            )
            conn.execute(
                """
                INSERT INTO omnia_learning_strategy_activation_events
                    (action, from_strategy_row_id, from_benchmark_run_id,
                     to_strategy_row_id, to_benchmark_run_id, reason)
                VALUES ('activate', %s, %s, %s, %s, %s)
                """,
                (
                    state["strategy_row_id"], state["benchmark_run_id"],
                    strategy_row["id"], request.benchmark_run_id, request.reason,
                ),
            )
            generation = state["generation"] + 1
        return {
            "strategy_id": strategy_id,
            "version": version,
            "status": "active",
            "generation": generation,
            "benchmark_run_id": request.benchmark_run_id,
            "message": "Approved strategy activated for live retrieval; rollback to defaults is available.",
        }

    @router.post("/v1/learning/benchmarks/strategies/active/rollback")
    def rollback_active_strategy(
        request: StrategyRollbackWrite,
        _: None = Depends(creator_dependency),
    ) -> dict[str, object]:
        with connection_factory() as conn:
            ensure_benchmark_schema(conn)
            ensure_strategy_schema(conn)
            ensure_strategy_run_link(conn)
            ensure_strategy_decision_schema(conn)
            ensure_strategy_activation_schema(conn)
            conn.execute("SELECT pg_advisory_xact_lock(1330790734, 9)")
            conn.execute(
                """
                INSERT INTO omnia_learning_strategy_activation_state(singleton_id)
                VALUES (1) ON CONFLICT (singleton_id) DO NOTHING
                """
            )
            state = conn.execute(
                """
                SELECT strategy_row_id, benchmark_run_id, generation
                FROM omnia_learning_strategy_activation_state
                WHERE singleton_id = 1 FOR UPDATE
                """
            ).fetchone()
            if state["strategy_row_id"] is None:
                raise HTTPException(status_code=409, detail="No active strategy to roll back")
            conn.execute(
                """
                UPDATE omnia_learning_strategy_activation_state
                SET strategy_row_id = NULL, benchmark_run_id = NULL,
                    generation = generation + 1, updated_at = NOW()
                WHERE singleton_id = 1
                """
            )
            conn.execute(
                """
                INSERT INTO omnia_learning_strategy_activation_events
                    (action, from_strategy_row_id, from_benchmark_run_id,
                     to_strategy_row_id, to_benchmark_run_id, reason)
                VALUES ('rollback', %s, %s, NULL, NULL, %s)
                """,
                (state["strategy_row_id"], state["benchmark_run_id"], request.reason),
            )
            generation = state["generation"] + 1
        return {
            "status": "defaults_restored",
            "generation": generation,
            "message": "Live retrieval has returned to its built-in default strategy.",
        }

    @router.get("/v1/learning/benchmarks/strategies/active")
    def get_active_strategy(
        _: None = Depends(creator_dependency),
    ) -> dict[str, object]:
        with connection_factory() as conn:
            manifest = load_active_learning_strategy_manifest(conn)
            state = conn.execute(
                """
                SELECT strategy_row_id, benchmark_run_id, generation, updated_at
                FROM omnia_learning_strategy_activation_state
                WHERE singleton_id = 1
                """
            ).fetchone()
            if not state or state["strategy_row_id"] is None:
                return {"status": "defaults", "strategy": None}
            if manifest is None:
                return {
                    "status": "approval_or_activation_integrity_invalid_fallback_to_defaults",
                    "strategy": None,
                    "generation": state["generation"],
                }
            return {
                "status": "active",
                "strategy": {
                    "strategy_id": manifest["strategy_id"],
                    "version": manifest["version"],
                    "fingerprint": manifest["fingerprint"],
                },
                "benchmark_run_id": state["benchmark_run_id"],
                "generation": state["generation"],
                "updated_at": state["updated_at"].isoformat(),
            }

    @router.get("/v1/learning/benchmarks/strategies/activation-history")
    def list_strategy_activation_history(
        _: None = Depends(creator_dependency),
    ) -> dict[str, object]:
        with connection_factory() as conn:
            ensure_benchmark_schema(conn)
            ensure_strategy_schema(conn)
            ensure_strategy_run_link(conn)
            ensure_strategy_decision_schema(conn)
            ensure_strategy_activation_schema(conn)
            rows = conn.execute(
                """
                SELECT e.id, e.action, e.from_benchmark_run_id, e.to_benchmark_run_id,
                       e.reason, e.created_by, e.created_at,
                       fs.strategy_id AS from_strategy_id, fs.version AS from_version,
                       ts.strategy_id AS to_strategy_id, ts.version AS to_version
                FROM omnia_learning_strategy_activation_events e
                LEFT JOIN omnia_learning_benchmark_strategies fs ON fs.id = e.from_strategy_row_id
                LEFT JOIN omnia_learning_benchmark_strategies ts ON ts.id = e.to_strategy_row_id
                ORDER BY e.id DESC LIMIT 100
                """
            ).fetchall()
        return {
            "items": [
                {**row, "created_at": row["created_at"].isoformat()}
                for row in rows
            ]
        }

    return router
