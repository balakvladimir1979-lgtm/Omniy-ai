"""PostgreSQL concurrency regressions for durable kernel lease recovery.

These tests require an isolated disposable DATABASE_URL supplied by CI.
"""
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

import main


DATABASE_URL = os.getenv("DATABASE_URL", "")
pytestmark = pytest.mark.skipif(
    not DATABASE_URL,
    reason="requires an isolated disposable PostgreSQL DATABASE_URL",
)


@pytest.fixture
def kernel_database():
    main.DATABASE_URL = DATABASE_URL
    main._kernel_schema_ready = False
    with main.kernel_connection():
        pass
    yield
    main._kernel_schema_ready = False


def insert_expired_run(run_id: str, *, attempts: int = 1, worker: str = "expired-worker"):
    with main.kernel_connection() as conn:
        conn.execute(
            """
            INSERT INTO omnia_kernel_runs
                (id, task, status, trace, memory, lease_owner, lease_expires_at, run_attempts)
            VALUES (%s, %s, 'running', %s::jsonb, '[]'::jsonb, %s,
                    clock_timestamp() - INTERVAL '1 second', %s)
            """,
            (run_id, "concurrent recovery regression", '[{"step":"started"}]', worker, attempts),
        )


def test_postgres_competing_recovery_workers_transition_expired_run_once(kernel_database):
    run_id = str(uuid.uuid4())
    insert_expired_run(run_id)
    barrier = Barrier(2)

    def recover():
        with main.kernel_connection() as conn:
            barrier.wait(timeout=5)
            return main.recover_expired_kernel_runs(conn)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(recover)
        second = pool.submit(recover)
        recovered_counts = [first.result(timeout=10), second.result(timeout=10)]

    assert sorted(recovered_counts) == [0, 1]
    with main.kernel_connection() as conn:
        row = conn.execute(
            "SELECT status, lease_owner, lease_expires_at, trace "
            "FROM omnia_kernel_runs WHERE id=%s",
            (run_id,),
        ).fetchone()

    assert row["status"] == "queued"
    assert row["lease_owner"] is None
    assert row["lease_expires_at"] is None
    recovery_events = [
        item for item in row["trace"]
        if isinstance(item, dict) and item.get("step") == "recovery"
    ]
    assert len(recovery_events) == 1
    assert recovery_events[0]["status"] == "requeued"


def test_postgres_recovery_fences_expired_worker_from_heartbeat_and_result_write(kernel_database):
    run_id = str(uuid.uuid4())
    stale_worker = "stale-worker-" + uuid.uuid4().hex
    insert_expired_run(run_id, worker=stale_worker)

    restarted_worker = "restarted-worker-" + uuid.uuid4().hex
    with main.kernel_connection() as conn:
        assert main.recover_expired_kernel_runs(conn) == 1
        # Simulate a fresh worker process claiming the durable queue entry
        # after the previous process disappeared. Other older queued jobs may
        # be selected first, so claim until this exact persisted run is found.
        reclaimed = None
        for _ in range(20):
            candidate = main.claim_kernel_run(conn, restarted_worker)
            if candidate is None:
                break
            if str(candidate["id"]) == run_id:
                reclaimed = candidate
                break
            # Leave unrelated queue entries available to other workers.
            conn.execute(
                "UPDATE omnia_kernel_runs SET status='queued',run_attempts=run_attempts-1,"
                "lease_owner=NULL,lease_expires_at=NULL WHERE id=%s AND lease_owner=%s",
                (candidate["id"], restarted_worker),
            )

    assert reclaimed is not None
    assert str(reclaimed["id"]) == run_id
    assert reclaimed["lease_owner"] == restarted_worker

    # The old process must neither renew nor overwrite the new process's lease.
    assert main.refresh_kernel_lease(run_id, stale_worker) is False
    with pytest.raises(main.KernelLeaseLost, match="refusing to overwrite"):
        main.persist_kernel_run(
            run_id, "completed", [{"step": "final", "status": "completed"}],
            "stale result", worker_id=stale_worker,
        )

    with main.kernel_connection() as conn:
        row = conn.execute(
            "SELECT status, result, lease_owner, run_attempts "
            "FROM omnia_kernel_runs WHERE id=%s",
            (run_id,),
        ).fetchone()
    assert row["status"] == "running"
    assert row["result"] == ""
    assert row["lease_owner"] == restarted_worker
    assert row["run_attempts"] == 2

    main.persist_kernel_run(
        run_id, "completed", [{"step": "final", "status": "completed"}],
        "restarted worker result", worker_id=restarted_worker,
    )
    with main.kernel_connection() as conn:
        final_row = conn.execute(
            "SELECT status, result, lease_owner FROM omnia_kernel_runs WHERE id=%s",
            (run_id,),
        ).fetchone()
    assert final_row["status"] == "completed"
    assert final_row["result"] == "restarted worker result"
    assert final_row["lease_owner"] is None

def test_postgres_terminal_persist_and_heartbeat_race_preserves_terminal_result(kernel_database):
    run_id = str(uuid.uuid4())
    worker = "terminal-race-worker-" + uuid.uuid4().hex
    with main.kernel_connection() as conn:
        conn.execute(
            """
            INSERT INTO omnia_kernel_runs
                (id, task, status, trace, memory, lease_owner, lease_expires_at, run_attempts)
            VALUES (%s, %s, 'running', %s::jsonb, '[]'::jsonb, %s,
                    clock_timestamp() + INTERVAL '60 seconds', 1)
            """,
            (run_id, "terminal persistence and heartbeat race", '[{"step":"started"}]', worker),
        )

    barrier = Barrier(2)

    def finish():
        barrier.wait(timeout=5)
        main.persist_kernel_run(
            run_id,
            "completed",
            [{"step": "final", "status": "completed"}],
            "confirmed terminal result",
            worker_id=worker,
        )
        return "completed"

    def heartbeat():
        barrier.wait(timeout=5)
        return main.refresh_kernel_lease(run_id, worker)

    with ThreadPoolExecutor(max_workers=2) as pool:
        finish_future = pool.submit(finish)
        heartbeat_future = pool.submit(heartbeat)
        assert finish_future.result(timeout=10) == "completed"
        heartbeat_result = heartbeat_future.result(timeout=10)

    assert heartbeat_result in {True, False}
    with main.kernel_connection() as conn:
        row = conn.execute(
            "SELECT status, result, lease_owner, lease_expires_at, trace "
            "FROM omnia_kernel_runs WHERE id=%s",
            (run_id,),
        ).fetchone()

    assert row["status"] == "completed"
    assert row["result"] == "confirmed terminal result"
    assert row["lease_owner"] is None
    assert row["lease_expires_at"] is None
    assert row["trace"][-1]["step"] == "final"

