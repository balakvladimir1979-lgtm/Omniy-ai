"""Creator-controlled API and durable storage for offline retrieval benchmarks."""
from __future__ import annotations

import json
from threading import Lock
from typing import Annotated, Callable

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, FiniteFloat, StrictInt, model_validator

from learning_benchmark import compare_ranking_sets
from learning_benchmark_dataset import load_benchmark_dataset
from learning_strategy_manifest import load_learning_strategy_manifest


PositiveRankId = Annotated[StrictInt, Field(gt=0)]
RankingList = Annotated[list[PositiveRankId], Field(max_length=10000)]


_schema_lock = Lock()
_schema_ready = False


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
            CREATE TABLE IF NOT EXISTS omnia_learning_benchmark_strategies (
                id BIGSERIAL PRIMARY KEY,
                strategy_id TEXT NOT NULL,
                version TEXT NOT NULL,
                fingerprint CHAR(64) NOT NULL CHECK (fingerprint ~ '^[0-9a-f]{64}
                id BIGSERIAL PRIMARY KEY,
                dataset_row_id BIGINT NOT NULL REFERENCES omnia_learning_benchmark_datasets(id) ON DELETE RESTRICT,
                strategy_id TEXT NOT NULL,
                strategy_version TEXT NOT NULL,
                k INTEGER NOT NULL CHECK (k BETWEEN 1 AND 100),
                max_regression DOUBLE PRECISION NOT NULL CHECK (max_regression BETWEEN 0 AND 1),
                result JSONB NOT NULL,
                passed BOOLEAN NOT NULL,
                created_by TEXT NOT NULL DEFAULT 'creator',
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_omnia_learning_benchmark_runs_recent
            ON omnia_learning_benchmark_runs(id DESC)
        """)
        conn.execute("""
            ALTER TABLE omnia_learning_benchmark_runs
            ADD COLUMN IF NOT EXISTS strategy_row_id BIGINT
            REFERENCES omnia_learning_benchmark_strategies(id) ON DELETE RESTRICT
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_omnia_learning_benchmark_runs_strategy
            ON omnia_learning_benchmark_runs(strategy_row_id, id DESC)
        """)
        _schema_ready = True


class BenchmarkDatasetWrite(BaseModel):
    dataset: dict[str, object]


class BenchmarkStrategyWrite(BaseModel):
    manifest: dict[str, object]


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


def build_learning_benchmark_router(
    connection_factory: Callable,
    creator_dependency: Callable,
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
        return {"items": [
            {**row, "strategy_fingerprint": row["strategy_fingerprint"].strip() if row["strategy_fingerprint"] else None,
             "created_at": row["created_at"].isoformat()}
            for row in rows
        ]}

    @router.post("/v1/learning/benchmarks/strategies")
    def create_strategy(
        request: BenchmarkStrategyWrite,
        _: None = Depends(creator_dependency),
    ) -> dict[str, object]:
        try:
            manifest = load_learning_strategy_manifest(request.manifest)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        serialized = json.dumps(
            {key: value for key, value in manifest.items() if key != "fingerprint"},
            ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        )
        with connection_factory() as conn:
            ensure_benchmark_schema(conn)
            conn.execute(
                """
                INSERT INTO omnia_learning_benchmark_strategies
                    (strategy_id, version, fingerprint, manifest)
                VALUES (%s, %s, %s, %s::jsonb)
                ON CONFLICT (strategy_id, version) DO NOTHING
                """,
                (manifest["strategy_id"], manifest["version"], manifest["fingerprint"], serialized),
            )
            row = conn.execute(
                """
                SELECT id, strategy_id, version, fingerprint, created_at
                FROM omnia_learning_benchmark_strategies
                WHERE strategy_id = %s AND version = %s
                """,
                (manifest["strategy_id"], manifest["version"]),
            ).fetchone()
            if row["fingerprint"].strip() != manifest["fingerprint"]:
                raise HTTPException(
                    status_code=409,
                    detail="This strategy version already exists with a different immutable manifest",
                )
        return {
            "item": {**row, "fingerprint": row["fingerprint"].strip(),
                     "created_at": row["created_at"].isoformat()},
            "execution_policy": "declarative_metadata_only_not_executable_or_activated",
        }

    @router.get("/v1/learning/benchmarks/strategies")
    def list_strategies(
        _: None = Depends(creator_dependency),
    ) -> dict[str, object]:
        with connection_factory() as conn:
            ensure_benchmark_schema(conn)
            rows = conn.execute(
                """
                SELECT id, strategy_id, version, fingerprint, created_at
                FROM omnia_learning_benchmark_strategies ORDER BY id DESC LIMIT 100
                """
            ).fetchall()
        return {
            "items": [
                {**row, "fingerprint": row["fingerprint"].strip(),
                 "created_at": row["created_at"].isoformat()}
                for row in rows
            ]
        }

    @router.get("/v1/learning/benchmarks/strategies/{strategy_id}/{version}")
    def get_strategy(
        strategy_id: str,
        version: str,
        _: None = Depends(creator_dependency),
    ) -> dict[str, object]:
        with connection_factory() as conn:
            ensure_benchmark_schema(conn)
            row = conn.execute(
                """
                SELECT id, strategy_id, version, fingerprint, manifest, created_at
                FROM omnia_learning_benchmark_strategies
                WHERE strategy_id = %s AND version = %s
                """,
                (strategy_id, version),
            ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Benchmark strategy version not found")
        return {
            "item": {**row, "fingerprint": row["fingerprint"].strip(),
                     "created_at": row["created_at"].isoformat()},
            "execution_policy": "declarative_metadata_only_not_executable_or_activated",
        }

    @router.post("/v1/learning/benchmarks/runs")
    def create_run(
        request: BenchmarkRunWrite,
        _: None = Depends(creator_dependency),
    ) -> dict[str, object]:
        with connection_factory() as conn:
            ensure_benchmark_schema(conn)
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

    @router.get("/v1/learning/benchmarks/runs")
    def list_runs(
        _: None = Depends(creator_dependency),
    ) -> dict[str, object]:
        with connection_factory() as conn:
            ensure_benchmark_schema(conn)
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

    return router
),
                manifest JSONB NOT NULL,
                created_by TEXT NOT NULL DEFAULT 'creator',
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                UNIQUE (strategy_id, version)
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_omnia_learning_benchmark_strategies_recent
            ON omnia_learning_benchmark_strategies(id DESC)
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


def build_learning_benchmark_router(
    connection_factory: Callable,
    creator_dependency: Callable,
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

    @router.post("/v1/learning/benchmarks/runs")
    def create_run(
        request: BenchmarkRunWrite,
        _: None = Depends(creator_dependency),
    ) -> dict[str, object]:
        with connection_factory() as conn:
            ensure_benchmark_schema(conn)
            dataset_row = conn.execute(
                """
                SELECT id, content FROM omnia_learning_benchmark_datasets
                WHERE dataset_id = %s AND fingerprint = %s
                """,
                (request.dataset_id, request.dataset_fingerprint),
            ).fetchone()
            if not dataset_row:
                raise HTTPException(status_code=404, detail="Benchmark dataset version not found")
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
            serialized_result = json.dumps(
                result, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            )
            row = conn.execute(
                """
                INSERT INTO omnia_learning_benchmark_runs
                    (dataset_row_id, strategy_id, strategy_version, k, max_regression, result, passed)
                VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s)
                RETURNING id, strategy_id, strategy_version, k, passed, created_at
                """,
                (
                    dataset_row["id"], request.strategy_id, request.strategy_version,
                    request.k, request.max_regression, serialized_result, result["passed"],
                ),
            ).fetchone()
        return {
            "item": {**row, "created_at": row["created_at"].isoformat()},
            "result": result,
            "activation_policy": "benchmark_only_creator_approval_and_separate_versioned_deployment",
        }

    @router.get("/v1/learning/benchmarks/runs")
    def list_runs(
        _: None = Depends(creator_dependency),
    ) -> dict[str, object]:
        with connection_factory() as conn:
            ensure_benchmark_schema(conn)
            rows = conn.execute(
                """
                SELECT r.id, d.dataset_id, d.fingerprint AS dataset_fingerprint,
                       r.strategy_id, r.strategy_version, r.k, r.passed, r.result, r.created_at
                FROM omnia_learning_benchmark_runs r
                JOIN omnia_learning_benchmark_datasets d ON d.id = r.dataset_row_id
                ORDER BY r.id DESC LIMIT 100
                """
            ).fetchall()
        return {"items": [{**row, "created_at": row["created_at"].isoformat()} for row in rows]}

    return router
