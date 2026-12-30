"""Creator-controlled API and durable storage for offline retrieval benchmarks."""
from __future__ import annotations

import hashlib
import json
from threading import Lock
from typing import Annotated, Callable

from fastapi import APIRouter, Depends, HTTPException, Path
from pydantic import BaseModel, Field, FiniteFloat, StrictInt, model_validator

from learning_benchmark import compare_ranking_sets
from learning_benchmark_dataset import load_benchmark_dataset
from learning_strategy_manifest import load_learning_strategy_manifest
from learning_strategy_api import ensure_strategy_schema, ensure_strategy_run_link


PositiveRankId = Annotated[StrictInt, Field(gt=0)]
RankingList = Annotated[list[PositiveRankId], Field(max_length=10000)]


_schema_lock = Lock()
_schema_ready = False


def _fingerprint_json(value: object) -> str:
    canonical = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def ensure_benchmark_schema(conn) -> None:
    """Create benchmark history tables once per process, safely across workers."""
    global _schema_ready
    if _schema_ready:
        return
    with _schema_lock:
        if _schema_ready:
            return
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
                result_fingerprint CHAR(64)
                    CHECK (result_fingerprint IS NULL OR result_fingerprint ~ '^[0-9a-f]{64}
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
        return self

class BenchmarkRetrievalRunWrite(BaseModel):
    dataset_id: str = Field(min_length=1, max_length=120)
    dataset_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    baseline_strategy_id: str = Field(min_length=1, max_length=120)
    baseline_strategy_version: str = Field(min_length=1, max_length=120)
    candidate_strategy_id: str = Field(min_length=1, max_length=120)
    candidate_strategy_version: str = Field(min_length=1, max_length=120)
    k: StrictInt = Field(default=10, ge=1, le=100)
    max_regression: FiniteFloat = Field(default=0.0, ge=0.0, le=1.0)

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
        run_id: int = Path(gt=0),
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
                    r.passed, r.result, r.created_at,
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

        return {
            "item": {
                "id": row["id"],
                "strategy_id": row["strategy_id"],
                "strategy_version": row["strategy_version"],
                "k": row["k"],
                "max_regression": row["max_regression"],
                "passed": row["passed"],
                "result": row["result"],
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
                "legacy_strategy_reference": strategy_verified is None,
            },
        }

    return router
),
                passed BOOLEAN NOT NULL,
                created_by TEXT NOT NULL DEFAULT 'creator',
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_omnia_learning_benchmark_runs_recent
            ON omnia_learning_benchmark_runs(id DESC)
        """)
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
        return self

class BenchmarkRetrievalRunWrite(BaseModel):
    dataset_id: str = Field(min_length=1, max_length=120)
    dataset_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    baseline_strategy_id: str = Field(min_length=1, max_length=120)
    baseline_strategy_version: str = Field(min_length=1, max_length=120)
    candidate_strategy_id: str = Field(min_length=1, max_length=120)
    candidate_strategy_version: str = Field(min_length=1, max_length=120)
    k: StrictInt = Field(default=10, ge=1, le=100)
    max_regression: FiniteFloat = Field(default=0.0, ge=0.0, le=1.0)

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
            row = conn.execute(
                """
                INSERT INTO omnia_learning_benchmark_runs
                    (dataset_row_id, strategy_row_id, strategy_id, strategy_version, k, max_regression, result, passed)
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                RETURNING id, strategy_id, strategy_version, k, passed, created_at
                """,
                (
                    dataset_row["id"], strategy_row["id"], request.strategy_id, request.strategy_version,
                    request.k, request.max_regression, serialized_result, result["passed"],
                ),
            ).fetchone()
        return {
            "item": {**row, "created_at": row["created_at"].isoformat()},
            "result": result,
            "activation_policy": "benchmark_only_creator_approval_and_separate_versioned_deployment",
            "strategy_fingerprint": strategy_row["fingerprint"].strip(),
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
                       r.k, r.passed, r.result, r.created_at
                FROM omnia_learning_benchmark_runs r
                JOIN omnia_learning_benchmark_datasets d ON d.id = r.dataset_row_id
                LEFT JOIN omnia_learning_benchmark_strategies s ON s.id = r.strategy_row_id
                ORDER BY r.id DESC LIMIT 100
                """
            ).fetchall()
        return {"items": [
            {**row,
             "strategy_fingerprint": row["strategy_fingerprint"].strip() if row["strategy_fingerprint"] else None,
             "created_at": row["created_at"].isoformat()}
            for row in rows
        ]}

    @router.get("/v1/learning/benchmarks/runs/{run_id}")
    def get_run(
        run_id: int = Path(gt=0),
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
                    r.passed, r.result, r.created_at,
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

        return {
            "item": {
                "id": row["id"],
                "strategy_id": row["strategy_id"],
                "strategy_version": row["strategy_version"],
                "k": row["k"],
                "max_regression": row["max_regression"],
                "passed": row["passed"],
                "result": row["result"],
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
                "legacy_strategy_reference": strategy_verified is None,
            },
        }

    return router
