"""Creator-controlled immutable strategy registry for offline retrieval benchmarks."""
from __future__ import annotations

import json
from threading import Lock
from typing import Callable

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from learning_strategy_manifest import load_learning_strategy_manifest


_schema_lock = Lock()
_schema_ready = False
_run_link_ready = False


class BenchmarkStrategyWrite(BaseModel):
    manifest: dict[str, object]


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


def ensure_strategy_schema(conn) -> None:
    global _schema_ready
    if _schema_ready and _schema_objects_exist(
        conn, ("omnia_learning_benchmark_strategies",)
    ):
        return
    with _schema_lock:
        if _schema_ready and _schema_objects_exist(
            conn, ("omnia_learning_benchmark_strategies",)
        ):
            return
        _schema_ready = False
        conn.execute("SELECT pg_advisory_xact_lock(1330790734, 5)")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS omnia_learning_benchmark_strategies (
                id BIGSERIAL PRIMARY KEY,
                strategy_id TEXT NOT NULL,
                version TEXT NOT NULL,
                fingerprint CHAR(64) NOT NULL CHECK (fingerprint ~ '^[0-9a-f]{64}$'),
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
            CREATE OR REPLACE FUNCTION omnia_reject_strategy_record_mutation()
            RETURNS trigger LANGUAGE plpgsql AS $$
            BEGIN
                RAISE EXCEPTION 'benchmark strategy versions are immutable';
            END;
            $$
        """)
        conn.execute("""
            DROP TRIGGER IF EXISTS omnia_learning_strategy_immutable
            ON omnia_learning_benchmark_strategies
        """)
        conn.execute("""
            CREATE TRIGGER omnia_learning_strategy_immutable
            BEFORE UPDATE OR DELETE OR TRUNCATE
            ON omnia_learning_benchmark_strategies
            FOR EACH STATEMENT
            EXECUTE FUNCTION omnia_reject_strategy_record_mutation()
        """)
        _schema_ready = True


def ensure_strategy_run_link(conn) -> None:
    """Add a nullable FK for new runs while preserving legacy benchmark history."""
    global _run_link_ready
    if _run_link_ready and _schema_objects_exist(
        conn, ("idx_omnia_learning_benchmark_runs_strategy",)
    ):
        return
    with _schema_lock:
        if _run_link_ready and _schema_objects_exist(
            conn, ("idx_omnia_learning_benchmark_runs_strategy",)
        ):
            return
        _run_link_ready = False
        conn.execute("SELECT pg_advisory_xact_lock(1330790734, 6)")
        conn.execute("""
            ALTER TABLE omnia_learning_benchmark_runs
            ADD COLUMN IF NOT EXISTS strategy_row_id BIGINT
            REFERENCES omnia_learning_benchmark_strategies(id) ON DELETE RESTRICT
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_omnia_learning_benchmark_runs_strategy
            ON omnia_learning_benchmark_runs(strategy_row_id, id DESC)
        """)
        _run_link_ready = True


def build_learning_strategy_router(
    connection_factory: Callable,
    creator_dependency: Callable,
) -> APIRouter:
    router = APIRouter()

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
            ensure_strategy_schema(conn)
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
            "item": {
                **row,
                "fingerprint": row["fingerprint"].strip(),
                "created_at": row["created_at"].isoformat(),
            },
            "execution_policy": "declarative_metadata_only_not_executable_or_activated",
        }

    @router.get("/v1/learning/benchmarks/strategies")
    def list_strategies(
        _: None = Depends(creator_dependency),
    ) -> dict[str, object]:
        with connection_factory() as conn:
            ensure_strategy_schema(conn)
            rows = conn.execute(
                """
                SELECT id, strategy_id, version, fingerprint, created_at
                FROM omnia_learning_benchmark_strategies ORDER BY id DESC LIMIT 100
                """
            ).fetchall()
        return {
            "items": [
                {
                    **row,
                    "fingerprint": row["fingerprint"].strip(),
                    "created_at": row["created_at"].isoformat(),
                }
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
            ensure_strategy_schema(conn)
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
            "item": {
                **row,
                "fingerprint": row["fingerprint"].strip(),
                "created_at": row["created_at"].isoformat(),
            },
            "execution_policy": "declarative_metadata_only_not_executable_or_activated",
        }

    return router
