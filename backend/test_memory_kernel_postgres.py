"""Real PostgreSQL integration tests for OMNIA durable memory and kernel leases.

Run only against an isolated, disposable PostgreSQL database (CI service container).
"""
import asyncio
import os
import uuid
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

import psycopg
import pytest

import main
from fastapi.testclient import TestClient


DATABASE_URL = os.getenv("DATABASE_URL", "")
client = TestClient(main.app)

pytestmark = pytest.mark.skipif(
    not DATABASE_URL,
    reason="requires an isolated disposable PostgreSQL DATABASE_URL",
)


@pytest.fixture(autouse=True)
def isolated_omnia_data_stores():
    main.DATABASE_URL = DATABASE_URL
    main._memory_schema_ready = False
    main._kernel_schema_ready = False
    main._learning_schema_ready = False
    main._reminder_schema_ready = False

    with main.memory_connection() as conn:
        conn.execute(
            "TRUNCATE omnia_memory_verification_events, omnia_memory_evidence, "
            "omnia_memory_provenance, omnia_memory RESTART IDENTITY CASCADE"
        )
    with main.kernel_connection() as conn:
        conn.execute("TRUNCATE omnia_kernel_runs")
    with main.learning_connection() as conn:
        conn.execute("TRUNCATE omnia_learning_proposals, omnia_learning_lessons RESTART IDENTITY")
    with main.reminder_connection() as conn:
        conn.execute("TRUNCATE omnia_delivery_review_events, omnia_reminder_delivery_receipts, omnia_reminders RESTART IDENTITY")

    yield

    with main.memory_connection() as conn:
        conn.execute(
            "TRUNCATE omnia_memory_verification_events, omnia_memory_evidence, "
            "omnia_memory_provenance, omnia_memory RESTART IDENTITY CASCADE"
        )
    with main.kernel_connection() as conn:
        conn.execute("TRUNCATE omnia_kernel_runs")
    with main.learning_connection() as conn:
        conn.execute("TRUNCATE omnia_learning_proposals, omnia_learning_lessons RESTART IDENTITY")
    with main.reminder_connection() as conn:
        conn.execute("TRUNCATE omnia_delivery_review_events, omnia_reminder_delivery_receipts, omnia_reminders RESTART IDENTITY")


@pytest.mark.parametrize("connection_factory", [main.history_connection, main.memory_connection, main.learning_connection, main.reminder_connection, main.push_connection])
def test_postgres_data_connections_apply_query_and_lock_timeouts(connection_factory):
    with connection_factory() as conn:
        settings = conn.execute(
            "SELECT current_setting('statement_timeout') AS statement_timeout, "
            "current_setting('lock_timeout') AS lock_timeout"
        ).fetchone()

    assert settings["statement_timeout"] == "15s"
    assert settings["lock_timeout"] == "5s"


def test_postgres_kernel_connection_applies_query_and_lock_timeouts():
    with main.kernel_connection() as conn:
        settings = conn.execute(
            "SELECT current_setting('statement_timeout') AS statement_timeout, "
            "current_setting('lock_timeout') AS lock_timeout"
        ).fetchone()

    assert settings["statement_timeout"] == "15s"
    assert settings["lock_timeout"] == "5s"


def test_postgres_reminder_claims_are_exclusive_and_expired_claims_recover():
    with main.reminder_connection() as conn:
        conn.execute(
            "INSERT INTO omnia_reminders(title, due_at) "
            "SELECT 'claim-test-' || n::text, NOW() - INTERVAL '1 minute' "
            "FROM generate_series(1, 4) AS n"
        )

    barrier = Barrier(2)

    def claim(worker_id):
        with main.reminder_connection() as conn:
            barrier.wait(timeout=5)
            return main.claim_due_reminders(conn, worker_id, limit=2)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(claim, "worker-a")
        second = pool.submit(claim, "worker-b")
        first_rows = first.result(timeout=10)
        second_rows = second.result(timeout=10)

    first_ids = {row["id"] for row in first_rows}
    second_ids = {row["id"] for row in second_rows}
    assert len(first_ids) == 2
    assert len(second_ids) == 2
    assert first_ids.isdisjoint(second_ids)

    reclaimed_id = next(iter(first_ids))
    with main.reminder_connection() as conn:
        conn.execute(
            "UPDATE omnia_reminders SET delivery_lease_expires_at = NOW() - INTERVAL '1 second' "
            "WHERE id = %s",
            (reclaimed_id,),
        )
    with main.reminder_connection() as conn:
        reclaimed = main.claim_due_reminders(conn, "worker-c", limit=1)
    assert [row["id"] for row in reclaimed] == [reclaimed_id]


def test_postgres_reminder_delivery_receipts_are_durable_idempotent_and_cascade():
    endpoint = "https://fcm.googleapis.com/fcm/send/integration-receipt"
    with main.reminder_connection() as conn:
        reminder = conn.execute(
            "INSERT INTO omnia_reminders(title, due_at) VALUES (%s, NOW()) RETURNING id",
            ("receipt-integration",),
        ).fetchone()
    reminder_id = reminder["id"]

    original_subscription = {
        "endpoint": endpoint, "p256dh": "original-public-key", "auth": "original-auth-key"
    }
    rotated_subscription = {
        "endpoint": endpoint, "p256dh": "rotated-public-key", "auth": "rotated-auth-key"
    }

    main.record_reminder_delivery_receipt(
        reminder_id, endpoint, "delivered",
        original_subscription["p256dh"], original_subscription["auth"],
    )
    main.record_reminder_delivery_receipt(
        reminder_id, endpoint, "delivered",
        original_subscription["p256dh"], original_subscription["auth"],
    )
    assert main.load_reminder_delivery_receipts(reminder_id, [original_subscription]) == {
        endpoint: "delivered"
    }
    # A late receipt from an in-flight worker using the old keys must not
    # suppress delivery to a newly registered subscription at the same endpoint.
    assert main.load_reminder_delivery_receipts(reminder_id, [rotated_subscription]) == {}
    main.record_reminder_delivery_receipt(
        reminder_id, endpoint, "delivered",
        original_subscription["p256dh"], original_subscription["auth"],
    )
    assert main.load_reminder_delivery_receipts(reminder_id, [rotated_subscription]) == {}
    main.record_reminder_delivery_receipt(
        reminder_id, endpoint, "delivered",
        rotated_subscription["p256dh"], rotated_subscription["auth"],
    )
    assert main.load_reminder_delivery_receipts(reminder_id, [rotated_subscription]) == {
        endpoint: "delivered"
    }

    with main.reminder_connection() as conn:
        count = conn.execute(
            "SELECT COUNT(*) AS total FROM omnia_reminder_delivery_receipts WHERE reminder_id=%s",
            (reminder_id,),
        ).fetchone()["total"]
        assert count == 1
        conn.execute("DELETE FROM omnia_reminders WHERE id=%s", (reminder_id,))

    assert main.load_reminder_delivery_receipts(reminder_id, [rotated_subscription]) == {}


def test_postgres_delivery_review_history_paginates_and_filters_real_audit_rows(monkeypatch):
    monkeypatch.setattr(main, "DELIVERY_OPERATOR_PASSWORD", "integration-delivery-password")
    monkeypatch.setattr(main, "DELIVERY_OPERATOR_ID", "integration-operator")
    monkeypatch.setattr(main, "SESSION_SECRET", "integration-session-secret-that-is-32-bytes-long")

    with main.reminder_connection() as conn:
        for channel, delivery_id, note in (
            ("telegram", 801, "Telegram provider confirmed receipt."),
            ("telegram", 801, "Telegram provider result remains unclear."),
            ("push", 802, "Push provider confirmed no receipt."),
        ):
            conn.execute(
                """INSERT INTO omnia_delivery_review_events
                       (channel, delivery_id, decision, note, operator_id, idempotency_key)
                   VALUES (%s, %s, %s, %s, %s, %s)""",
                (channel, delivery_id, "unable_to_determine", note,
                 "integration-operator", str(uuid.uuid4())),
            )

    token = client.post(
        "/v1/delivery/operator/session",
        json={"password": "integration-delivery-password"},
    ).json()["access_token"]
    response = client.get(
        "/v1/delivery/reviews?limit=1&channel=telegram&delivery_id=801",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert len(payload["items"]) == 1
    assert payload["items"][0]["channel"] == "telegram"
    assert payload["items"][0]["delivery_id"] == 801
    assert payload["has_more"] is True
    assert payload["next_before_id"] == payload["items"][0]["id"]
    assert "idempotency_key" not in payload["items"][0]


def test_postgres_memory_write_list_search_and_delete_round_trip():
    saved = main.save_memory(
        main.MemoryWrite(
            text="OMNIA integration memory remembers the silver coin catalog reference",
            memory_kind="fact",
            source="forged_external_source",
            confidence=0.8,
            task_id="postgres-memory-roundtrip",
        ),
        None,
    )
    memory_id = saved["item"]["id"]

    listed = main.list_memory(None)
    assert any(item["id"] == memory_id for item in listed["items"])
    stored = next(item for item in listed["items"] if item["id"] == memory_id)
    assert stored["provenance"]["source"] == "user_input"
    assert stored["provenance"]["verification_status"] == "unverified"

    found = main.search_memory("silver coin catalog", 5, None)
    assert any(item["id"] == memory_id for item in found["items"])

    assert main.delete_memory(memory_id, None) == {"deleted": True}
    assert all(item["id"] != memory_id for item in main.list_memory(None)["items"])


def test_postgres_memory_search_matches_russian_inflected_forms():
    with main.memory_connection() as conn:
        saved = conn.execute(
            "INSERT INTO omnia_memory(text) VALUES(%s) RETURNING id",
            ("Редкая монета из старой коллекции",),
        ).fetchone()

    found = main.retrieve_relevant_memories("редкие монеты", limit=5)
    assert any(item["id"] == saved["id"] for item in found)



def test_memory_retention_skips_parent_locked_during_evidence_submission():
    with main.memory_connection() as conn:
        target = conn.execute(
            "INSERT INTO omnia_memory(text) VALUES(%s) RETURNING id",
            ("Old memory protected by concurrent evidence submission",),
        ).fetchone()
        memory_id = target["id"]
        for index in range(200):
            conn.execute(
                "INSERT INTO omnia_memory(text) VALUES(%s)",
                (f"Retention filler memory {index}",),
            )

    started = Event()

    def save_new_memory():
        started.set()
        return main.save_memory(
            main.MemoryWrite(
                text="New memory triggers bounded retention pruning",
                memory_kind="note",
                confidence=0.5,
                task_id="memory-retention-concurrent-evidence",
            ),
            None,
        )

    with ThreadPoolExecutor(max_workers=1) as executor:
        with main.memory_connection() as conn:
            conn.execute(
                "SELECT id FROM omnia_memory WHERE id=%s FOR KEY SHARE",
                (memory_id,),
            ).fetchone()
            future = executor.submit(save_new_memory)
            assert started.wait(timeout=3)
            # Retention must skip the locked parent rather than wait and then
            # cascade-delete evidence committed by the writer holding this lock.
            saved = future.result(timeout=5)
            assert saved["item"]["id"]
            conn.execute(
                "INSERT INTO omnia_memory_evidence"
                "(memory_id,source_name,evidence_url,evidence_summary,submitted_by,evidence_status) "
                "VALUES(%s,'Concurrent source','https://example.org/retention-race',"
                "'Evidence committed while retention is pruning','creator','submitted')",
                (memory_id,),
            )

    with main.memory_connection() as conn:
        retained = conn.execute("SELECT id FROM omnia_memory WHERE id=%s", (memory_id,)).fetchone()
    assert retained is not None
    evidence = main.list_memory_evidence(memory_id, None)
    assert len(evidence["items"]) == 1
    assert evidence["items"][0]["evidence_status"] == "submitted"


def test_memory_retention_skips_parent_locked_during_relation_creation():
    with main.memory_connection() as conn:
        source = conn.execute(
            "INSERT INTO omnia_memory(text) VALUES(%s) RETURNING id",
            ("Old memory protected by concurrent relation creation",),
        ).fetchone()
        source_id = source["id"]
        for index in range(200):
            conn.execute(
                "INSERT INTO omnia_memory(text) VALUES(%s)",
                (f"Relation retention filler memory {index}",),
            )
        target = conn.execute(
            "INSERT INTO omnia_memory(text) VALUES(%s) RETURNING id",
            ("Newest target memory for the relation retention race",),
        ).fetchone()
        target_id = target["id"]

    started = Event()

    def save_new_memory():
        started.set()
        return main.save_memory(
            main.MemoryWrite(
                text="New memory triggers retention while a relation writer holds a parent",
                memory_kind="note",
                confidence=0.5,
                task_id="memory-retention-concurrent-relation",
            ),
            None,
        )

    with ThreadPoolExecutor(max_workers=1) as executor:
        with main.memory_connection() as conn:
            conn.execute(
                "SELECT id FROM omnia_memory WHERE id=%s FOR KEY SHARE",
                (source_id,),
            ).fetchone()
            future = executor.submit(save_new_memory)
            assert started.wait(timeout=3)
            saved = future.result(timeout=5)
            assert saved["item"]["id"]
            relation = main.create_memory_relation(
                source_id,
                main.MemoryRelationWrite(
                    target_memory_id=target_id,
                    relation_type="related_to",
                    confidence=0.8,
                    rationale="Both records describe the same documented subject.",
                ),
                None,
            )
            assert relation["item"]["source_memory_id"] == source_id
            assert relation["item"]["target_memory_id"] == target_id

    with main.memory_connection() as conn:
        retained = conn.execute(
            "SELECT id FROM omnia_memory WHERE id=%s", (source_id,)
        ).fetchone()
        edge = conn.execute(
            "SELECT id FROM omnia_memory_relations "
            "WHERE source_memory_id=%s AND target_memory_id=%s AND relation_type='related_to'",
            (source_id, target_id),
        ).fetchone()
    assert retained is not None
    assert edge is not None


def test_postgres_memory_delete_is_blocked_by_submitted_evidence():
    saved = main.save_memory(
        main.MemoryWrite(
            text="A memory item with submitted evidence must not be silently deleted",
            memory_kind="fact",
            confidence=0.7,
            task_id="postgres-memory-delete-submitted-evidence",
        ),
        None,
    )
    memory_id = saved["item"]["id"]
    evidence = main.submit_memory_evidence(
        memory_id,
        main.MemoryEvidenceWrite(
            source_name="Pending catalog",
            evidence_url="https://example.org/pending-catalog-record",
            evidence_summary="Submitted evidence awaiting independent review.",
        ),
        None,
    )
    assert evidence["item"]["evidence_status"] == "submitted"

    with pytest.raises(main.HTTPException) as blocked:
        main.delete_memory(memory_id, None)
    assert blocked.value.status_code == 409
    assert "evidence" in blocked.value.detail.casefold()
    assert "retained" in blocked.value.detail.casefold()
    assert "remove or reassign" not in blocked.value.detail.casefold()
    assert any(item["id"] == memory_id for item in main.list_memory(None)["items"])


def test_postgres_memory_evidence_verification_and_immutable_audit_round_trip():
    saved = main.save_memory(
        main.MemoryWrite(
            text="OMNIA integration fact requires two independent source records",
            memory_kind="fact",
            confidence=0.7,
            task_id="postgres-memory-verification",
        ),
        None,
    )
    memory_id = saved["item"]["id"]

    first = main.submit_memory_evidence(
        memory_id,
        main.MemoryEvidenceWrite(
            source_name="Catalog A",
            evidence_url="https://example.org/catalog-a/item-17",
            evidence_summary="First catalog record for the integration test item.",
        ),
        None,
    )
    second = main.submit_memory_evidence(
        memory_id,
        main.MemoryEvidenceWrite(
            source_name="Archive B",
            evidence_url="https://archive.example.net/record-17",
            evidence_summary="Second archive record for the integration test item.",
        ),
        None,
    )
    evidence_ids = [first["item"]["id"], second["item"]["id"]]

    decision = main.record_memory_verification(
        memory_id,
        main.MemoryVerificationDecision(
            verification_status="verified",
            evidence_ids=evidence_ids,
            rationale="Two source records were checked and matched against the same item.",
        ),
        "postgres-integration-verifier",
    )
    assert decision["verification_status"] == "verified"
    assert decision["evidence_ids"] == evidence_ids

    audit = main.list_memory_verification_events(memory_id, None)
    assert audit["count"] == 1
    assert audit["items"][0]["new_status"] == "verified"
    assert audit["items"][0]["verifier_id"] == "postgres-integration-verifier"

    evidence = main.list_memory_evidence(memory_id, None)
    assert {item["evidence_status"] for item in evidence["items"]} == {"reviewed"}

    with pytest.raises(main.HTTPException) as blocked:
        main.delete_memory(memory_id, None)
    assert blocked.value.status_code == 409


def test_postgres_memory_evidence_rejection_persists_audit_and_blocks_delete():
    saved = main.save_memory(
        main.MemoryWrite(
            text="Submitted evidence may be rejected without erasing its audit history",
            memory_kind="fact",
            confidence=0.6,
            task_id="postgres-memory-evidence-rejection",
        ),
        None,
    )
    memory_id = saved["item"]["id"]
    evidence = main.submit_memory_evidence(
        memory_id,
        main.MemoryEvidenceWrite(
            source_name="Unreliable catalog",
            evidence_url="https://example.org/unreliable-record",
            evidence_summary="Submitted source that will be rejected by the creator.",
        ),
        None,
    )
    evidence_id = evidence["item"]["id"]

    rejected = main.reject_memory_evidence(
        memory_id,
        evidence_id,
        main.MemoryEvidenceRejection(
            rationale="Source conflicts with the primary catalog record."
        ),
        None,
    )
    assert rejected["evidence_status"] == "rejected"

    listed = main.list_memory_evidence(memory_id, None)
    assert listed["items"][0]["evidence_status"] == "rejected"
    history = main.list_memory_evidence_review_events(memory_id, None)
    assert history["count"] == 1
    assert history["items"][0]["evidence_id"] == evidence_id
    assert history["items"][0]["new_status"] == "rejected"
    assert history["items"][0]["rationale"] == "Source conflicts with the primary catalog record."

    with pytest.raises(main.HTTPException) as blocked:
        main.delete_memory(memory_id, None)
    assert blocked.value.status_code == 409


def test_kernel_heartbeat_database_io_does_not_block_event_loop(monkeypatch):
    started = Event()
    release = Event()

    def blocking_refresh(run_id, worker_id):
        started.set()
        return release.wait(timeout=3)

    monkeypatch.setattr(main, "refresh_kernel_lease", blocking_refresh)

    async def exercise():
        loop = asyncio.get_running_loop()
        scheduled_at = loop.time()
        callback_times = []
        loop.call_later(0.15, lambda: callback_times.append(loop.time()))
        heartbeat = asyncio.create_task(
            main.refresh_kernel_lease_async("heartbeat-event-loop-test", "worker-test")
        )
        try:
            assert await asyncio.wait_for(asyncio.to_thread(started.wait, 1), timeout=1)
            await asyncio.sleep(0.25)
            assert callback_times, "event loop timer was starved by synchronous database I/O"
            assert callback_times[0] - scheduled_at < 0.75
        finally:
            release.set()
            heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)

    asyncio.run(exercise())


def assert_kernel_adapter_keeps_event_loop_responsive(async_operation, monkeypatch, target):
    started = Event()
    release = Event()

    def blocking_operation(*args, **kwargs):
        started.set()
        release.wait(timeout=3)
        return None

    monkeypatch.setattr(main, target, blocking_operation)

    async def exercise():
        loop = asyncio.get_running_loop()
        scheduled_at = loop.time()
        callback_times = []
        loop.call_later(0.15, lambda: callback_times.append(loop.time()))
        operation = asyncio.create_task(async_operation())
        try:
            assert await asyncio.wait_for(asyncio.to_thread(started.wait, 1), timeout=1)
            await asyncio.sleep(0.25)
            assert callback_times, f"{target} blocked the async event loop"
            assert callback_times[0] - scheduled_at < 0.75
        finally:
            release.set()
            operation.cancel()
            await asyncio.gather(operation, return_exceptions=True)

    asyncio.run(exercise())


def test_chat_memory_retrieval_does_not_block_event_loop(monkeypatch):
    assert_kernel_adapter_keeps_event_loop_responsive(
        lambda: main.retrieve_relevant_memories_async("chat memory responsiveness", limit=8),
        monkeypatch,
        "retrieve_relevant_memories",
    )


def test_chat_learning_retrieval_does_not_block_event_loop(monkeypatch):
    assert_kernel_adapter_keeps_event_loop_responsive(
        lambda: main.retrieve_relevant_learning_lessons_async("chat learning responsiveness", limit=6),
        monkeypatch,
        "retrieve_relevant_learning_lessons",
    )


def test_kernel_progress_persistence_does_not_block_event_loop(monkeypatch):
    assert_kernel_adapter_keeps_event_loop_responsive(
        lambda: main.persist_kernel_run_async(
            "kernel-test", "running", [], worker_id="worker-test"
        ),
        monkeypatch,
        "persist_kernel_run",
    )


def test_kernel_memory_retrieval_does_not_block_event_loop(monkeypatch):
    assert_kernel_adapter_keeps_event_loop_responsive(
        lambda: main.retrieve_kernel_context_async("event loop responsiveness test"),
        monkeypatch,
        "retrieve_relevant_memories",
    )


def test_kernel_queue_claim_does_not_block_event_loop(monkeypatch):
    class FakeConnection:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

    monkeypatch.setattr(main, "kernel_connection", lambda: FakeConnection())
    monkeypatch.setattr(main, "recover_expired_kernel_runs", lambda conn: 0)
    assert_kernel_adapter_keeps_event_loop_responsive(
        lambda: main.claim_kernel_run_async("worker-test"),
        monkeypatch,
        "claim_kernel_run",
    )


def test_postgres_kernel_worker_lease_rejects_stale_owner_and_persists_owner_result():
    run_id = str(uuid.uuid4())
    with main.kernel_connection() as conn:
        conn.execute(
            """
            INSERT INTO omnia_kernel_runs
                (id, task, status, trace, lease_owner, lease_expires_at)
            VALUES (%s, %s, 'running', '[]'::jsonb, %s, NOW() + INTERVAL '60 seconds')
            """,
            (run_id, "PostgreSQL kernel lease integration", "worker-owner"),
        )

    with pytest.raises(RuntimeError, match="lease lost"):
        main.persist_kernel_run(
            run_id,
            "running",
            [{"step": "unauthorized", "status": "completed"}],
            worker_id="different-worker",
        )

    with main.kernel_connection() as conn:
        row = conn.execute(
            "SELECT status, trace, lease_owner FROM omnia_kernel_runs WHERE id=%s",
            (run_id,),
        ).fetchone()
    assert row["status"] == "running"
    assert row["trace"] == []
    assert row["lease_owner"] == "worker-owner"

    main.persist_kernel_run(
        run_id,
        "completed",
        [{"step": "execution", "status": "completed"}],
        result="integration result",
        worker_id="worker-owner",
    )
    with main.kernel_connection() as conn:
        row = conn.execute(
            "SELECT status, result, lease_owner, lease_expires_at FROM omnia_kernel_runs WHERE id=%s",
            (run_id,),
        ).fetchone()
    assert row["status"] == "completed"
    assert row["result"] == "integration result"
    assert row["lease_owner"] is None
    assert row["lease_expires_at"] is None



def test_postgres_kernel_expired_lease_cannot_be_renewed_or_persisted_by_same_worker():
    run_id = str(uuid.uuid4())
    with main.kernel_connection() as conn:
        conn.execute(
            """
            INSERT INTO omnia_kernel_runs
                (id, task, status, trace, lease_owner, lease_expires_at)
            VALUES (
                %s, %s, 'running', '[]'::jsonb, %s,
                clock_timestamp() - INTERVAL '1 second'
            )
            """,
            (run_id, "Expired kernel lease must remain fenced", "worker-stale"),
        )

    assert main.refresh_kernel_lease(run_id, "worker-stale") is False
    with pytest.raises(RuntimeError, match="lease lost"):
        main.persist_kernel_run(
            run_id,
            "running",
            [{"step": "stale_write", "status": "completed"}],
            worker_id="worker-stale",
        )

    with main.kernel_connection() as conn:
        row = conn.execute(
            """
            SELECT status, trace, lease_owner,
                   lease_expires_at <= clock_timestamp() AS lease_expired
            FROM omnia_kernel_runs WHERE id=%s
            """,
            (run_id,),
        ).fetchone()

    assert row["status"] == "running"
    assert row["trace"] == []
    assert row["lease_owner"] == "worker-stale"
    assert row["lease_expired"] is True




def test_postgres_kernel_reclaimed_attempt_fences_previous_worker_in_same_process():
    run_id = str(uuid.uuid4())
    with main.kernel_connection() as conn:
        conn.execute(
            """
            INSERT INTO omnia_kernel_runs (id, task, status, trace)
            VALUES (%s, %s, 'queued', '[]'::jsonb)
            """,
            (run_id, "A reclaimed attempt must fence its predecessor"),
        )
        first = main.claim_kernel_run(conn, "attempt-token-one")
    assert str(first["id"]) == run_id
    assert first["lease_owner"] == "attempt-token-one"

    with main.kernel_connection() as conn:
        conn.execute(
            """
            UPDATE omnia_kernel_runs
            SET lease_expires_at = clock_timestamp() - INTERVAL '1 second'
            WHERE id = %s
            """,
            (run_id,),
        )
        assert main.recover_expired_kernel_runs(conn) == 1
        second = main.claim_kernel_run(conn, "attempt-token-two")

    assert str(second["id"]) == run_id
    assert second["lease_owner"] == "attempt-token-two"
    assert main.refresh_kernel_lease(run_id, "attempt-token-one") is False
    with pytest.raises(RuntimeError, match="lease lost"):
        main.persist_kernel_run(
            run_id,
            "running",
            [{"step": "stale_attempt", "status": "completed"}],
            worker_id="attempt-token-one",
        )

    main.persist_kernel_run(
        run_id,
        "completed",
        [{"step": "current_attempt", "status": "completed"}],
        result="current attempt result",
        worker_id="attempt-token-two",
    )
    with main.kernel_connection() as conn:
        row = conn.execute(
            "SELECT status, result, trace FROM omnia_kernel_runs WHERE id=%s",
            (run_id,),
        ).fetchone()
    assert row["status"] == "completed"
    assert row["result"] == "current attempt result"
    assert row["trace"] == [{"step": "current_attempt", "status": "completed"}]



def test_postgres_kernel_closed_loop_persists_team_audit_and_final_synthesis(monkeypatch):
    run_id = str(uuid.uuid4())
    with main.kernel_connection() as conn:
        conn.execute(
            "INSERT INTO omnia_kernel_runs "
            "(id, task, status, trace, memory, lease_owner, lease_expires_at) "
            "VALUES (%s, %s, 'running', '[]'::jsonb, '[]'::jsonb, %s, NOW() + INTERVAL '5 minutes')",
            (run_id, "Integration test: plan a safe memory review", "integration-worker"),
        )

    async def fake_team(request, creator_session, http_request, progress_callback=None, plan_progress_callback=None):
        stages = [
            {
                "agent": "planner",
                "status": "completed",
                "model": "test-agent",
                "reply": "A bounded plan with explicit checks and no external side effects.",
            },
            {
                "agent": "reviewer",
                "status": "completed",
                "model": "test-agent",
                "reply": "An independent review with no unresolved issues.",
            },
        ]
        if progress_callback:
            await asyncio.gather(*(progress_callback(stage) for stage in stages))
        return {
            "stages": stages,
            "completed_agents": ["planner", "reviewer"],
            "failed_agents": [],
            "partial": False,
        }

    async def fake_route(messages, instructions, max_output_tokens, **kwargs):
        if "аудитор" in instructions.casefold():
            return "СТАТУС: ПРОВЕРЕНО\nНЕЗАКРЫТЫЕ ЗАМЕЧАНИЯ: 0\nНЕПОДТВЕРЖДЁННЫЕ УТВЕРЖДЕНИЯ: 0\nКритерии выполнены; неподтверждённых фактов нет.", "test-auditor"
        return "Итог интеграционного испытания: цикл завершён и сохранён.", "test-synthesizer"

    monkeypatch.setattr(main, "_run_team_impl", fake_team)
    monkeypatch.setattr(main, "route_ai_request", fake_route)

    main.asyncio.run(
        main.run_closed_kernel(
            run_id,
            "Составь безопасный план проверки долговременной памяти OMNIA.",
            [],
            "integration-worker",
        )
    )

    with main.kernel_connection() as conn:
        row = conn.execute(
            "SELECT status, result, trace FROM omnia_kernel_runs WHERE id=%s",
            (run_id,),
        ).fetchone()

    assert row["status"] == "completed"
    assert "цикл завершён" in row["result"]
    statuses = {
        (step.get("step"), step.get("status"))
        for step in row["trace"]
        if isinstance(step, dict)
    }
    assert ("memory_retrieval", "completed") in statuses
    assert ("planning_and_specialists", "completed") in statuses
    assert ("agent_checkpoint", "completed") in statuses
    checkpoint_agents = {
        step.get("agent")
        for step in row["trace"]
        if isinstance(step, dict) and step.get("step") == "agent_checkpoint"
    }
    assert checkpoint_agents == {"planner", "reviewer"}
    assert ("independent_audit", "completed") in statuses
    assert ("targeted_correction", "skipped") in statuses
    assert ("final_synthesis", "completed") in statuses



def test_memory_delete_serializes_with_concurrent_verification_audit():
    saved = main.save_memory(
        main.MemoryWrite(
            text="Concurrent verification and deletion must serialize",
            memory_kind="fact",
            confidence=0.8,
            task_id="memory-delete-verification-race",
        ),
        None,
    )
    memory_id = saved["item"]["id"]
    started = Event()

    def attempt_delete():
        started.set()
        return main.delete_memory(memory_id, None)

    with ThreadPoolExecutor(max_workers=1) as executor:
        with main.memory_connection() as conn:
            conn.execute(
                "SELECT id FROM omnia_memory WHERE id=%s FOR UPDATE",
                (memory_id,),
            ).fetchone()
            future = executor.submit(attempt_delete)
            assert started.wait(timeout=3)
            time.sleep(0.2)
            assert not future.done(), "deletion should wait for the verification transaction's parent-row lock"
            conn.execute(
                """
                INSERT INTO omnia_memory_verification_events
                    (memory_id, verifier_id, previous_status, new_status, evidence_ids, rationale)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (
                    memory_id,
                    "integration-verifier",
                    "unverified",
                    "corroborated",
                    [],
                    "Concurrent audit commit must win before deletion proceeds.",
                ),
            )

        with pytest.raises(main.HTTPException) as blocked:
            future.result(timeout=5)
        assert blocked.value.status_code == 409

    assert any(item["id"] == memory_id for item in main.list_memory(None)["items"])



def test_postgres_learning_retrieval_finds_old_relevant_lesson_beyond_recent_300():
    with main.learning_connection() as conn:
        old = conn.execute(
            "INSERT INTO omnia_learning_lessons(category, lesson, evidence) "
            "VALUES (%s, %s, %s) RETURNING id",
            (
                "reasoning",
                "quartz telescope calibration must be cross-checked",
                "A historical integration lesson about calibration evidence.",
            ),
        ).fetchone()
        conn.execute(
            "INSERT INTO omnia_learning_lessons(category, lesson, evidence) "
            "SELECT 'other', 'irrelevant recent entry ' || n::text, "
            "'Nothing connected to this topic.' "
            "FROM generate_series(1, 350) AS n"
        )

    relevant = main.retrieve_relevant_learning_lessons(
        "quartz telescope calibration", limit=6
    )
    assert any(item["id"] == old["id"] for item in relevant)


def test_postgres_revoked_learning_lessons_are_preserved_but_not_retrieved():
    lesson = main.create_learning_lesson(
        main.LearningLessonWrite(
            category="reasoning",
            lesson="Использовать подтверждённые основания для выводов.",
            evidence="Регрессионные проверки и независимый разбор.",
        ),
        None,
    )["item"]
    lesson_id = lesson["id"]
    before = main.list_learning_lessons(None)["items"]
    assert any(item["id"] == lesson_id and item["revoked_at"] is None for item in before)

    revoked = main.revoke_learning_lesson(
        lesson_id,
        main.LearningLessonRevocation(
            reason="Повторная проверка выявила, что исходное правило вводит в заблуждение."
        ),
        None,
    )
    assert revoked["item"]["id"] == lesson_id
    assert revoked["item"]["revoked_at"]

    after = main.list_learning_lessons(None)["items"]
    retained = next(item for item in after if item["id"] == lesson_id)
    assert retained["revoked_at"] is not None
    assert retained["revocation_reason"].startswith("Повторная проверка")
    with main.learning_connection() as conn:
        active = conn.execute(
            "SELECT id FROM omnia_learning_lessons WHERE id=%s AND revoked_at IS NULL",
            (lesson_id,),
        ).fetchone()
    assert active is None
    with pytest.raises(main.HTTPException) as error:
        main.revoke_learning_lesson(
            lesson_id,
            main.LearningLessonRevocation(
                reason="Повторная проверка подтвердила необходимость отзыва."
            ),
            None,
        )
    assert error.value.status_code == 409


def test_postgres_controlled_learning_requires_approval_and_is_idempotent():
    baseline_lessons = main.list_learning_lessons(None)["items"]

    rejected = main.create_learning_proposal(
        main.LearningProposalWrite(
            title="Rejected integration proposal",
            observed_issue="A test issue that must not become an active lesson.",
            proposed_change="Do not apply the rejected proposed behavior.",
            validation_plan="Confirm the rejected proposal is absent from approved lessons.",
        ),
        None,
    )["item"]
    assert rejected["status"] == "pending"
    assert len(main.list_learning_lessons(None)["items"]) == len(baseline_lessons)

    rejected_decision = main.decide_learning_proposal(
        rejected["id"],
        main.LearningDecision(decision="rejected"),
        None,
    )
    assert rejected_decision["item"]["status"] == "rejected"
    assert len(main.list_learning_lessons(None)["items"]) == len(baseline_lessons)

    approved = main.create_learning_proposal(
        main.LearningProposalWrite(
            title="Approved integration proposal",
            observed_issue="A test issue with a reproducible validation plan.",
            proposed_change="Apply the approved test lesson to relevant future tasks.",
            validation_plan="Confirm the lesson is stored only after creator approval.",
        ),
        None,
    )["item"]
    assert approved["status"] == "pending"
    assert len(main.list_learning_lessons(None)["items"]) == len(baseline_lessons)

    approved_decision = main.decide_learning_proposal(
        approved["id"],
        main.LearningDecision(decision="approved"),
        None,
    )
    assert approved_decision["item"]["status"] == "approved"
    lessons = main.list_learning_lessons(None)["items"]
    assert len(lessons) == len(baseline_lessons) + 1
    assert lessons[0]["lesson"] == approved["proposed_change"]

    with pytest.raises(main.HTTPException) as duplicate_decision:
        main.decide_learning_proposal(
            approved["id"],
            main.LearningDecision(decision="rejected"),
            None,
        )
    assert duplicate_decision.value.status_code == 404
    assert len(main.list_learning_lessons(None)["items"]) == len(baseline_lessons) + 1



def test_postgres_expired_kernel_lease_recovery_requeues_or_fails_at_attempt_limit():
    retry_id = str(uuid.uuid4())
    exhausted_id = str(uuid.uuid4())
    missing_lease_id = str(uuid.uuid4())

    with main.kernel_connection() as conn:
        conn.execute(
            """
            INSERT INTO omnia_kernel_runs
                (id, task, status, trace, run_attempts, lease_owner, lease_expires_at)
            VALUES
                (%s, %s, 'running', '[]'::jsonb, 1, 'crashed-worker', NOW() - INTERVAL '1 second'),
                (%s, %s, 'running', '[]'::jsonb, 3, 'exhausted-worker', NOW() - INTERVAL '1 second'),
                (%s, %s, 'running', '[]'::jsonb, 3, 'missing-expiry-worker', NULL)
            """,
            (
                retry_id,
                "Retry expired kernel lease",
                exhausted_id,
                "Fail kernel run after maximum attempts",
                missing_lease_id,
                "Recover kernel run with missing lease expiry",
            ),
        )
        recovered = main.recover_expired_kernel_runs(conn)
        assert recovered == 3

        rows = conn.execute(
            "SELECT id, status, result, trace, run_attempts, lease_owner, lease_expires_at, completed_at "
            "FROM omnia_kernel_runs WHERE id::text = ANY(%s)",
            ([retry_id, exhausted_id, missing_lease_id],),
        ).fetchall()

    by_id = {str(row["id"]): row for row in rows}
    retry = by_id[retry_id]
    assert retry["status"] == "queued"
    assert retry["run_attempts"] == 1
    assert retry["lease_owner"] is None
    assert retry["lease_expires_at"] is None
    assert retry["completed_at"] is None
    assert any(
        item.get("step") == "recovery" and item.get("status") == "requeued"
        for item in retry["trace"]
        if isinstance(item, dict)
    )
    assert any(
        item.get("step") == "trace_integrity_input"
        and item.get("status") == "degraded"
        for item in retry["trace"]
        if isinstance(item, dict)
    )

    for run_id in (exhausted_id, missing_lease_id):
        failed = by_id[run_id]
        assert failed["status"] == "failed"
        assert failed["run_attempts"] == 3
        assert failed["lease_owner"] is None
        assert failed["lease_expires_at"] is None
        assert failed["completed_at"] is not None
        assert any(
            item.get("step") == "recovery"
            and item.get("error") == "recovery_attempt_limit"
            for item in failed["trace"]
            if isinstance(item, dict)
        )
        assert any(
            item.get("step") == "trace_integrity_input"
            and item.get("status") == "degraded"
            for item in failed["trace"]
            if isinstance(item, dict)
        )
        assert "лимит восстановлений" in failed["result"]


def test_postgres_kernel_workers_atomically_claim_distinct_queued_runs():
    run_ids = [str(uuid.uuid4()), str(uuid.uuid4())]
    with main.kernel_connection() as conn:
        for run_id, task in zip(run_ids, ("Concurrent claim A", "Concurrent claim B")):
            conn.execute(
                "INSERT INTO omnia_kernel_runs (id, task, status, trace, memory) "
                "VALUES (%s, %s, 'queued', "
                """'[{"step":"agent_checkpoint","agent":"cached-agent","status":"completed","reply":"saved reply"}]'::jsonb, """
                "'[]'::jsonb)",
                (run_id, task),
            )

    start = Barrier(2)

    def claim(worker_id):
        with main.kernel_connection() as conn:
            start.wait(timeout=5)
            return main.claim_kernel_run(conn, worker_id)

    worker_ids = ["worker-a", "worker-b"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(claim, worker_ids))

    claimed_ids = [str(row["id"]) for row in rows]
    assert len(set(claimed_ids)) == 2
    assert set(claimed_ids) == set(run_ids)
    assert {row["lease_owner"] for row in rows} == set(worker_ids)
    assert all(row["trace"][0]["agent"] == "cached-agent" for row in rows)
    assert all(row["trace"][0]["reply"] == "saved reply" for row in rows)
    with main.kernel_connection() as conn:
        persisted = conn.execute(
            "SELECT id::text AS id, status, run_attempts, lease_owner "
            "FROM omnia_kernel_runs WHERE id::text = ANY(%s)",
            (run_ids,),
        ).fetchall()
    assert {row["id"] for row in persisted} == set(run_ids)
    assert all(row["status"] == "running" and row["run_attempts"] == 1 for row in persisted)
    assert {row["lease_owner"] for row in persisted} == set(worker_ids)



def test_postgres_memory_relation_retrieval_is_fair_per_selected_memory():
    with main.memory_connection() as conn:
        selected = conn.execute(
            "INSERT INTO omnia_memory(text) VALUES (%s), (%s) RETURNING id, text",
            (
                "fair relation retrieval anchor quartz topic",
                "fair relation retrieval anchor quartz topic secondary",
            ),
        ).fetchall()
        source_id, secondary_id = [row["id"] for row in selected]
        targets = conn.execute(
            "INSERT INTO omnia_memory(text) "
            "SELECT 'relation target ' || n::text FROM generate_series(1, 406) AS n "
            "RETURNING id"
        ).fetchall()
        target_ids = [row["id"] for row in targets]
        conn.execute(
            "INSERT INTO omnia_memory_relations "
            "(source_memory_id, target_memory_id, relation_type, rationale) "
            "VALUES (%s, %s, 'related_to', 'Secondary memory relation')",
            (secondary_id, target_ids[405]),
        )
        conn.execute(
            "INSERT INTO omnia_memory_relations "
            "(source_memory_id, target_memory_id, relation_type, rationale) "
            "SELECT %s, target_id, 'related_to', 'High-degree anchor relation' "
            "FROM UNNEST(%s::BIGINT[]) AS target_id",
            (source_id, target_ids[:405]),
        )

    retrieved = main.retrieve_relevant_memories("fair relation retrieval anchor quartz", limit=2)
    by_id = {item["id"]: item for item in retrieved}
    assert source_id in by_id
    assert secondary_id in by_id
    assert any(
        relation["related_memory_id"] == target_ids[405]
        for relation in by_id[secondary_id]["relations"]
    )



def test_postgres_memory_retrieval_includes_bounded_evidence_metadata():
    saved = main.save_memory(
        main.MemoryWrite(
            text="evidence context integration amethyst lighthouse catalog record",
            memory_kind="fact",
            confidence=0.8,
            task_id="evidence-context-integration",
        ),
        None,
    )
    memory_id = saved["item"]["id"]
    with main.memory_connection() as conn:
        conn.execute(
            "INSERT INTO omnia_memory_evidence "
            "(memory_id,source_name,evidence_url,evidence_summary,submitted_by,evidence_status) "
            "VALUES (%s,%s,%s,%s,%s,%s)",
            (
                memory_id,
                "Integration catalog",
                "https://example.org/amethyst-record",
                "Catalog entry supplied for later review",
                "creator",
                "submitted",
            ),
        )

    retrieved = main.retrieve_relevant_memories(
        "evidence context integration amethyst lighthouse", limit=1
    )
    assert retrieved
    item = next(item for item in retrieved if item["id"] == memory_id)
    assert item["evidence_status"] == "available"
    assert len(item["evidence"]) == 1
    assert item["evidence"][0]["source_name"] == "Integration catalog"
    assert item["evidence"][0]["evidence_status"] == "submitted"

def test_postgres_memory_retrieval_matches_english_inflected_forms():
    saved = main.save_memory(
        main.MemoryWrite(
            text="Optical calibration procedure for scientific instruments",
            memory_kind="note",
            confidence=0.7,
            task_id="english-memory-stemming",
        ),
        None,
    )
    memory_id = saved["item"]["id"]

    results = main.retrieve_relevant_memories("calibrations procedures", limit=5)

    assert results
    match = next(item for item in results if item["id"] == memory_id)
    assert match["relevance"] > 0



def test_rejected_memory_evidence_cannot_be_reused_for_verification():
    saved = main.save_memory(
        main.MemoryWrite(
            text="Rejected evidence must never support a later verification decision",
            memory_kind="fact",
            confidence=0.5,
            task_id="rejected-evidence-verification-guard",
        ),
        None,
    )
    memory_id = saved["item"]["id"]
    rejected = main.submit_memory_evidence(
        memory_id,
        main.MemoryEvidenceWrite(
            source_name="Rejected source",
            evidence_url="https://example.org/rejected-source",
            evidence_summary="A source explicitly rejected during review.",
        ),
        None,
    )
    accepted_candidate = main.submit_memory_evidence(
        memory_id,
        main.MemoryEvidenceWrite(
            source_name="Unreviewed source",
            evidence_url="https://archive.example.net/unreviewed-source",
            evidence_summary="A second source that has not been reviewed.",
        ),
        None,
    )

    main.reject_memory_evidence(
        memory_id,
        rejected["item"]["id"],
        main.MemoryEvidenceRejection(
            rationale="The submitted record contradicts the primary catalog."
        ),
        None,
    )

    with pytest.raises(main.HTTPException) as blocked:
        main.record_memory_verification(
            memory_id,
            main.MemoryVerificationDecision(
                verification_status="verified",
                evidence_ids=[rejected["item"]["id"], accepted_candidate["item"]["id"]],
                rationale="This decision must be rejected because one source was rejected.",
            ),
            "postgres-integration-verifier",
        )
    assert blocked.value.status_code == 422

    with main.memory_connection() as conn:
        provenance = conn.execute(
            "SELECT verification_status FROM omnia_memory_provenance WHERE memory_id=%s",
            (memory_id,),
        ).fetchone()
        events = conn.execute(
            "SELECT COUNT(*) AS count FROM omnia_memory_verification_events WHERE memory_id=%s",
            (memory_id,),
        ).fetchone()
    assert provenance["verification_status"] == "unverified"
    assert events["count"] == 0

    evidence = main.list_memory_evidence(memory_id, None)["items"]
    statuses = {item["id"]: item["evidence_status"] for item in evidence}
    assert statuses[rejected["item"]["id"]] == "rejected"
    assert statuses[accepted_candidate["item"]["id"]] == "submitted"

def test_memory_evidence_submission_serializes_with_concurrent_delete():
    saved = main.save_memory(
        main.MemoryWrite(
            text="Concurrent evidence submission and deletion must serialize",
            memory_kind="fact",
            confidence=0.7,
            task_id="memory-evidence-delete-race",
        ),
        None,
    )
    memory_id = saved["item"]["id"]
    started = Event()

    def submit_evidence():
        started.set()
        return main.submit_memory_evidence(
            memory_id,
            main.MemoryEvidenceWrite(
                source_name="Concurrent catalog",
                evidence_url="https://example.org/concurrent-catalog",
                evidence_summary="A source submitted while deletion is in progress.",
            ),
            None,
        )

    with ThreadPoolExecutor(max_workers=1) as executor:
        with main.memory_connection() as conn:
            conn.execute(
                "SELECT id FROM omnia_memory WHERE id=%s FOR UPDATE",
                (memory_id,),
            ).fetchone()
            future = executor.submit(submit_evidence)
            assert started.wait(timeout=3)
            time.sleep(0.2)
            assert not future.done(), "evidence submission should wait for the parent's deletion lock"
            conn.execute("DELETE FROM omnia_memory WHERE id=%s", (memory_id,))

        with pytest.raises(main.HTTPException) as missing:
            future.result(timeout=5)
        assert missing.value.status_code == 404



def test_postgres_learning_retrieval_marks_candidate_window_truncation():
    with main.learning_connection() as conn:
        conn.execute(
            "INSERT INTO omnia_learning_lessons(category, lesson, evidence) "
            "SELECT 'reasoning', 'quartz telescope calibration lesson ' || n::text, "
            "'cross-check the calibration record ' || n::text "
            "FROM generate_series(1, 301) AS n"
        )

    manifest = {
        "schema_version": 1,
        "strategy_id": "postgres-candidate-window-test",
        "version": "1.0.0",
        "description": "Verify the configured candidate window is reported",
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
    found = main.retrieve_relevant_learning_lessons(
        "quartz telescope calibration", limit=6, strategy_manifest=manifest
    )

    assert len(found) == 6
    assert all(item["candidate_window_truncated"] is True for item in found)


def test_kernel_idempotency_lookup_does_not_block_event_loop(monkeypatch):
    assert_kernel_adapter_keeps_event_loop_responsive(
        lambda: main.find_kernel_run_by_request_key_async(
            "22222222-2222-4222-8222-222222222222"
        ),
        monkeypatch,
        "find_kernel_run_by_request_key",
    )


def test_kernel_run_acceptance_insert_does_not_block_event_loop(monkeypatch):
    assert_kernel_adapter_keeps_event_loop_responsive(
        lambda: main.create_kernel_run_record_async(
            "11111111-1111-4111-8111-111111111111",
            "kernel acceptance responsiveness",
            [],
            None,
            [{"step": "accepted", "status": "completed", "detail": "accepted"}],
        ),
        monkeypatch,
        "create_kernel_run_record",
    )


def test_postgres_kernel_recovery_skips_worker_transition_locked_until_lease_is_renewed():
    run_id = str(uuid.uuid4())
    with main.kernel_connection() as conn:
        conn.execute(
            """
            INSERT INTO omnia_kernel_runs
                (id, task, status, trace, run_attempts, lease_owner, lease_expires_at)
            VALUES (%s, %s, 'running', '[]'::jsonb, 1, 'worker-a',
                    clock_timestamp() - INTERVAL '1 second')
            """,
            (run_id, "Kernel recovery must not race a lease renewal"),
        )

    with main.kernel_connection() as locked_conn:
        locked_conn.execute(
            "SELECT id FROM omnia_kernel_runs WHERE id=%s FOR UPDATE",
            (run_id,),
        ).fetchone()

        def recover_in_own_transaction():
            with main.kernel_connection() as recovery_conn:
                return main.recover_expired_kernel_runs(recovery_conn)

        with ThreadPoolExecutor(max_workers=1) as pool:
            # The live worker transition owns the row lock. Recovery must skip
            # it rather than act on a stale lease-expiry observation.
            assert pool.submit(recover_in_own_transaction).result(timeout=10) == 0

        locked_conn.execute(
            """
            UPDATE omnia_kernel_runs
            SET lease_expires_at=clock_timestamp() + INTERVAL '90 seconds',
                updated_at=NOW()
            WHERE id=%s AND status='running' AND lease_owner='worker-a'
            """,
            (run_id,),
        )

    with main.kernel_connection() as conn:
        assert main.recover_expired_kernel_runs(conn) == 0
        row = conn.execute(
            """
            SELECT status, lease_owner, lease_expires_at > clock_timestamp() AS lease_live
            FROM omnia_kernel_runs WHERE id=%s
            """,
            (run_id,),
        ).fetchone()

    assert row["status"] == "running"
    assert row["lease_owner"] == "worker-a"
    assert row["lease_live"] is True


def test_postgres_kernel_expired_lease_recovery_is_bounded_per_batch():
    run_ids = [str(uuid.uuid4()) for _ in range(main.MAX_KERNEL_RECOVERY_BATCH + 1)]
    with main.kernel_connection() as conn:
        conn.cursor().executemany(
            """
            INSERT INTO omnia_kernel_runs
                (id, task, status, trace, run_attempts, lease_owner, lease_expires_at)
            VALUES (%s, %s, 'running', '[]'::jsonb, 1, 'stale-worker',
                    clock_timestamp() - INTERVAL '1 second')
            """,
            [(run_id, f"bounded recovery test {index}") for index, run_id in enumerate(run_ids)],
        )
        recovered = main.recover_expired_kernel_runs(conn)

    assert recovered == main.MAX_KERNEL_RECOVERY_BATCH
    with main.kernel_connection() as conn:
        rows = conn.execute(
            "SELECT status, count(*) AS count FROM omnia_kernel_runs "
            "WHERE id::text = ANY(%s) GROUP BY status",
            (run_ids,),
        ).fetchall()

    counts = {row["status"]: row["count"] for row in rows}
    assert counts == {
        "queued": main.MAX_KERNEL_RECOVERY_BATCH,
        "running": 1,
    }

    with main.kernel_connection() as conn:
        recovered_remaining = main.recover_expired_kernel_runs(conn)
    assert recovered_remaining == 1

    with main.kernel_connection() as conn:
        final_rows = conn.execute(
            "SELECT status, count(*) AS count FROM omnia_kernel_runs "
            "WHERE id::text = ANY(%s) GROUP BY status",
            (run_ids,),
        ).fetchall()
    final_counts = {row["status"]: row["count"] for row in final_rows}
    assert final_counts == {"queued": main.MAX_KERNEL_RECOVERY_BATCH + 1}


def test_postgres_concurrent_duplicate_memory_relations_create_exactly_one_edge():
    source = main.save_memory(
        main.MemoryWrite(
            text="Source memory for concurrent relation idempotency",
            memory_kind="fact",
            confidence=0.8,
            task_id="memory-relation-concurrent-source",
        ),
        None,
    )["item"]
    target = main.save_memory(
        main.MemoryWrite(
            text="Target memory for concurrent relation idempotency",
            memory_kind="fact",
            confidence=0.8,
            task_id="memory-relation-concurrent-target",
        ),
        None,
    )["item"]

    barrier = Barrier(2)

    def create_relation():
        barrier.wait(timeout=5)
        try:
            return main.create_memory_relation(
                source["id"],
                main.MemoryRelationWrite(
                    target_memory_id=target["id"],
                    relation_type="supports",
                    confidence=0.9,
                    rationale="Concurrent duplicate requests must create one explicit edge.",
                ),
                None,
            )
        except main.HTTPException as exc:
            return exc

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(create_relation)
        second = pool.submit(create_relation)
        results = [first.result(timeout=10), second.result(timeout=10)]

    successes = [result for result in results if isinstance(result, dict)]
    conflicts = [
        result for result in results
        if isinstance(result, main.HTTPException) and result.status_code == 409
    ]
    assert len(successes) == 1
    assert len(conflicts) == 1

    with main.memory_connection() as conn:
        edges = conn.execute(
            "SELECT id FROM omnia_memory_relations "
            "WHERE source_memory_id=%s AND target_memory_id=%s AND relation_type='supports'",
            (source["id"], target["id"]),
        ).fetchall()
    assert len(edges) == 1


def test_postgres_memory_and_provenance_write_roll_back_atomically():
    memory_text = "Atomic memory provenance rollback regression"
    constraint_name = "test_reject_memory_provenance_insert"
    with main.memory_connection() as conn:
        conn.execute(
            f"ALTER TABLE omnia_memory_provenance ADD CONSTRAINT {constraint_name} "
            "CHECK (memory_kind <> 'fact')"
        )

    try:
        with pytest.raises(psycopg.errors.CheckViolation):
            main.save_memory(
                main.MemoryWrite(
                    text=memory_text,
                    memory_kind="fact",
                    confidence=0.7,
                    task_id="memory-atomicity-regression",
                ),
                None,
            )
    finally:
        with main.memory_connection() as conn:
            conn.execute(
                f"ALTER TABLE omnia_memory_provenance DROP CONSTRAINT IF EXISTS {constraint_name}"
            )

    with main.memory_connection() as conn:
        persisted = conn.execute(
            "SELECT id FROM omnia_memory WHERE text=%s", (memory_text,)
        ).fetchall()
        provenance = conn.execute(
            "SELECT memory_id FROM omnia_memory_provenance "
            "WHERE task_id='memory-atomicity-regression'"
        ).fetchall()
    assert persisted == []
    assert provenance == []

def test_postgres_kernel_request_idempotency_race_persists_one_winning_run():
    request_key = str(uuid.uuid4())
    memory = ["same durable context"]
    initial_trace = [
        {"step": "accepted", "status": "completed", "detail": "accepted once"}
    ]
    barrier = Barrier(2)

    def accept(run_id):
        barrier.wait(timeout=5)
        return main.create_kernel_run_record(
            run_id,
            "Concurrent idempotent kernel acceptance",
            memory,
            request_key,
            initial_trace,
        )

    run_ids = [str(uuid.uuid4()), str(uuid.uuid4())]
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(accept, run_ids[0])
        second = pool.submit(accept, run_ids[1])
        results = [first.result(timeout=10), second.result(timeout=10)]

    persisted_ids = {str(result["id"]) for result in results}
    assert len(persisted_ids) == 1
    assert sorted(result["deduplicated"] for result in results) == [False, True]
    winner_id = next(iter(persisted_ids))

    with main.kernel_connection() as conn:
        rows = conn.execute(
            "SELECT id::text AS id, task, memory, status, trace, request_key::text AS request_key "
            "FROM omnia_kernel_runs WHERE request_key=%s",
            (request_key,),
        ).fetchall()

    assert len(rows) == 1
    assert rows[0]["id"] == winner_id
    assert rows[0]["task"] == "Concurrent idempotent kernel acceptance"
    assert rows[0]["memory"] == memory
    assert rows[0]["status"] == "queued"
    assert rows[0]["trace"] == initial_trace
    assert rows[0]["request_key"] == request_key

    with pytest.raises(main.HTTPException) as conflict:
        main.create_kernel_run_record(
            str(uuid.uuid4()),
            "Different task must not reuse the same idempotency key",
            memory,
            request_key,
            initial_trace,
        )
    assert conflict.value.status_code == 409

def test_postgres_kernel_idempotency_replays_completed_run_without_requeueing():
    request_key = str(uuid.uuid4())
    run_id = str(uuid.uuid4())
    task = "Completed durable kernel request replay"
    memory = ["stable request context"]
    initial_trace = [{"step": "accepted", "status": "completed"}]

    accepted = main.create_kernel_run_record(
        run_id, task, memory, request_key, initial_trace
    )
    assert accepted["deduplicated"] is False
    assert str(accepted["id"]) == run_id

    worker_id = "completed-idempotency-worker-" + uuid.uuid4().hex
    with main.kernel_connection() as conn:
        claimed = main.claim_kernel_run(conn, worker_id)
    assert str(claimed["id"]) == run_id

    completed_trace = [
        *initial_trace,
        {"step": "final", "status": "completed", "summary": "durable result"},
    ]
    main.persist_kernel_run(
        run_id, "completed", completed_trace, "durable result",
        worker_id=worker_id,
    )

    replay = main.create_kernel_run_record(
        str(uuid.uuid4()), task, memory, request_key, initial_trace
    )
    assert replay["deduplicated"] is True
    assert str(replay["id"]) == run_id
    assert replay["status"] == "completed"
    assert replay["trace"] == completed_trace

    with main.kernel_connection() as conn:
        rows = conn.execute(
            "SELECT id::text AS id, status, result FROM omnia_kernel_runs WHERE request_key=%s",
            (request_key,),
        ).fetchall()
    assert rows == [{
        "id": run_id,
        "status": "completed",
        "result": "durable result",
    }]

    with pytest.raises(main.HTTPException) as task_conflict:
        main.create_kernel_run_record(
            str(uuid.uuid4()), "different task", memory, request_key, initial_trace
        )
    assert task_conflict.value.status_code == 409

    with pytest.raises(main.HTTPException) as memory_conflict:
        main.create_kernel_run_record(
            str(uuid.uuid4()), task, ["different context"], request_key, initial_trace
        )
    assert memory_conflict.value.status_code == 409
