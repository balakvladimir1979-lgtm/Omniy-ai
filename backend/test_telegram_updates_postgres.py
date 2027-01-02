"""PostgreSQL integration tests for durable Telegram webhook update claims."""
from concurrent.futures import ThreadPoolExecutor
import os
import time
import uuid

import psycopg
import pytest

import main


DATABASE_URL = os.getenv("DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="requires disposable PostgreSQL DATABASE_URL")


@pytest.fixture(autouse=True)
def isolated_telegram_update_table():
    main.DATABASE_URL = DATABASE_URL
    main._telegram_update_schema_ready = False
    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute("DROP TABLE IF EXISTS omnia_telegram_updates")
    yield
    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute("DROP TABLE IF EXISTS omnia_telegram_updates")
    main._telegram_update_schema_ready = False


def new_update_id():
    return int(uuid.uuid4().int % (2**62))


def test_postgres_telegram_update_claim_deduplicates_completed_updates():
    update_id = new_update_id()
    assert main.claim_telegram_update(update_id, "worker-a") == "claimed"
    assert main.complete_telegram_update(update_id, "worker-a") is True
    assert main.claim_telegram_update(update_id, "worker-b") == "completed"

    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute(
            "SELECT status,attempts FROM omnia_telegram_updates WHERE update_id=%s",
            (update_id,),
        ).fetchone()
    assert row == ("completed", 1)


def test_postgres_telegram_update_claim_is_atomic_across_workers():
    update_id = new_update_id()

    def claim(index):
        return main.claim_telegram_update(update_id, f"worker-{index}")

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(claim, range(32)))

    assert results.count("claimed") == 1
    assert results.count("busy") == 31


def test_postgres_telegram_update_expired_lease_can_be_reclaimed():
    update_id = new_update_id()
    assert main.claim_telegram_update(update_id, "stale-worker") == "claimed"

    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute(
            "UPDATE omnia_telegram_updates SET lease_expires_at=clock_timestamp()-INTERVAL '1 second' WHERE update_id=%s",
            (update_id,),
        )

    assert main.claim_telegram_update(update_id, "recovery-worker") == "claimed"
    assert main.complete_telegram_update(update_id, "stale-worker") is False
    assert main.complete_telegram_update(update_id, "recovery-worker") is True



def test_postgres_telegram_update_lease_renewal_and_release_are_owner_fenced():
    update_id = new_update_id()
    assert main.claim_telegram_update(update_id, "worker-a") == "claimed"

    # A different worker cannot extend or release the current owner's lease.
    assert main.renew_telegram_update(update_id, "worker-b") is False
    main.release_telegram_update(update_id, "worker-b")
    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute(
            "SELECT status,lease_owner FROM omnia_telegram_updates WHERE update_id=%s",
            (update_id,),
        ).fetchone()
    assert row == ("processing", "worker-a")

    assert main.renew_telegram_update(update_id, "worker-a") is True
    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute(
            "UPDATE omnia_telegram_updates SET lease_expires_at=clock_timestamp()-INTERVAL '1 second' WHERE update_id=%s",
            (update_id,),
        )

    # An expired lease cannot be revived by its former owner.
    assert main.renew_telegram_update(update_id, "worker-a") is False
    assert main.claim_telegram_update(update_id, "worker-b") == "claimed"
    main.release_telegram_update(update_id, "worker-a")
    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute(
            "SELECT status,lease_owner FROM omnia_telegram_updates WHERE update_id=%s",
            (update_id,),
        ).fetchone()
    assert row == ("processing", "worker-b")

def test_postgres_telegram_update_failed_claim_can_be_retried():
    update_id = new_update_id()
    assert main.claim_telegram_update(update_id, "worker-a") == "claimed"
    main.release_telegram_update(update_id, "worker-a")
    assert main.claim_telegram_update(update_id, "worker-b") == "claimed"
    assert main.complete_telegram_update(update_id, "worker-b") is True


def test_postgres_telegram_update_retention_prunes_only_old_completed_rows():
    old_id, active_id = new_update_id(), new_update_id()
    assert main.claim_telegram_update(old_id, "worker-old") == "claimed"
    assert main.complete_telegram_update(old_id, "worker-old") is True
    assert main.claim_telegram_update(active_id, "worker-active") == "claimed"

    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute(
            "UPDATE omnia_telegram_updates SET completed_at=clock_timestamp()-INTERVAL '31 days' WHERE update_id=%s",
            (old_id,),
        )
        main.prune_telegram_updates(conn)

    with psycopg.connect(DATABASE_URL) as conn:
        old = conn.execute("SELECT 1 FROM omnia_telegram_updates WHERE update_id=%s", (old_id,)).fetchone()
        active = conn.execute("SELECT status FROM omnia_telegram_updates WHERE update_id=%s", (active_id,)).fetchone()
    assert old is None
    assert active == ("processing",)

def test_postgres_telegram_update_retry_increments_attempts_after_failed_claim():
    update_id = new_update_id()
    assert main.claim_telegram_update(update_id, "worker-a") == "claimed"
    main.release_telegram_update(update_id, "worker-a")

    assert main.claim_telegram_update(update_id, "worker-b") == "claimed"
    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute(
            "SELECT status, lease_owner, attempts "
            "FROM omnia_telegram_updates WHERE update_id=%s",
            (update_id,),
        ).fetchone()

    assert row == ("processing", "worker-b", 2)
    assert main.complete_telegram_update(update_id, "worker-b") is True

def test_postgres_telegram_update_retention_prunes_stale_rows_in_bounded_batches():
    stale_ids = [new_update_id() for _ in range(105)]
    schema_conn = main.telegram_update_connection()
    schema_conn.close()
    with psycopg.connect(DATABASE_URL) as conn:
        conn.cursor().executemany(
            """
            INSERT INTO omnia_telegram_updates
                (update_id, status, lease_owner, lease_expires_at, attempts, updated_at)
            VALUES (%s, %s, NULL, NULL, 1, clock_timestamp()-INTERVAL '31 days')
            """,
            [
                (update_id, "failed" if index % 2 == 0 else "processing")
                for index, update_id in enumerate(stale_ids)
            ],
        )
        first_batch = main.prune_telegram_updates(conn)
        remaining_after_first = conn.execute(
            "SELECT COUNT(*) FROM omnia_telegram_updates WHERE update_id = ANY(%s)",
            (stale_ids,),
        ).fetchone()[0]
        second_batch = main.prune_telegram_updates(conn)

    assert first_batch == 100
    assert remaining_after_first == 5
    assert second_batch == 5

    with psycopg.connect(DATABASE_URL) as conn:
        remaining = conn.execute(
            "SELECT COUNT(*) FROM omnia_telegram_updates WHERE update_id = ANY(%s)",
            (stale_ids,),
        ).fetchone()[0]
    assert remaining == 0


def test_postgres_telegram_update_retention_prunes_stale_failed_and_processing_rows():
    failed_id, expired_id, live_id = (new_update_id() for _ in range(3))
    assert main.claim_telegram_update(failed_id, "worker-failed") == "claimed"
    main.release_telegram_update(failed_id, "worker-failed")
    assert main.claim_telegram_update(expired_id, "worker-expired") == "claimed"
    assert main.claim_telegram_update(live_id, "worker-live") == "claimed"

    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute(
            "UPDATE omnia_telegram_updates "
            "SET updated_at=clock_timestamp()-INTERVAL '31 days' "
            "WHERE update_id=%s",
            (failed_id,),
        )
        conn.execute(
            "UPDATE omnia_telegram_updates "
            "SET updated_at=clock_timestamp()-INTERVAL '31 days', "
            "lease_expires_at=clock_timestamp()-INTERVAL '1 second' "
            "WHERE update_id=%s",
            (expired_id,),
        )
        # Even if updated_at is stale, a still-live lease must never be pruned.
        conn.execute(
            "UPDATE omnia_telegram_updates "
            "SET updated_at=clock_timestamp()-INTERVAL '31 days', "
            "lease_expires_at=clock_timestamp()+INTERVAL '1 hour' "
            "WHERE update_id=%s",
            (live_id,),
        )
        main.prune_telegram_updates(conn)

    with psycopg.connect(DATABASE_URL) as conn:
        remaining = conn.execute(
            "SELECT update_id,status FROM omnia_telegram_updates WHERE update_id = ANY(%s)",
            ([failed_id, expired_id, live_id],),
        ).fetchall()
        stale_index = conn.execute(
            "SELECT indexdef FROM pg_indexes "
            "WHERE schemaname=current_schema() "
            "AND tablename='omnia_telegram_updates' "
            "AND indexname='idx_omnia_telegram_updates_stale_retention'"
        ).fetchone()

    assert remaining == [(live_id, "processing")]
    assert stale_index is not None
    assert "updated_at" in stale_index[0]
    assert "failed" in stale_index[0] and "processing" in stale_index[0]



def test_postgres_telegram_retention_skips_rows_locked_by_live_worker_transition():
    update_id = new_update_id()
    assert main.claim_telegram_update(update_id, "worker-a") == "claimed"
    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute(
            "UPDATE omnia_telegram_updates "
            "SET updated_at=clock_timestamp()-INTERVAL '31 days', "
            "lease_expires_at=clock_timestamp()-INTERVAL '1 second' "
            "WHERE update_id=%s",
            (update_id,),
        )

    with psycopg.connect(DATABASE_URL) as lock_conn:
        lock_conn.execute(
            "SELECT update_id FROM omnia_telegram_updates "
            "WHERE update_id=%s FOR UPDATE",
            (update_id,),
        ).fetchone()
        def prune_in_own_transaction():
            with psycopg.connect(DATABASE_URL) as prune_conn:
                return main.prune_telegram_updates(prune_conn)

        with ThreadPoolExecutor(max_workers=1) as pool:
            prune_future = pool.submit(prune_in_own_transaction)
            # The pruning transaction must skip a row locked by another worker,
            # rather than queue behind it and later delete a newly reclaimed lease.
            assert prune_future.result(timeout=5) == 0

    assert main.claim_telegram_update(update_id, "worker-b") == "claimed"
    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute(
            "SELECT status,lease_owner FROM omnia_telegram_updates WHERE update_id=%s",
            (update_id,),
        ).fetchone()
    assert row == ("processing", "worker-b")



def test_postgres_telegram_delivery_unknown_is_not_reclaimed_or_released():
    update_id = new_update_id()
    assert main.claim_telegram_update(update_id, "worker-a") == "claimed"
    assert main.mark_telegram_delivery_unknown(update_id, "worker-a") is True

    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute(
            "SELECT status, lease_owner FROM omnia_telegram_updates WHERE update_id=%s",
            (update_id,),
        ).fetchone()
    assert row == ("delivery_unknown", "worker-a")

    # Even after the lease expires, a second webhook delivery must not resend blindly.
    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute(
            "UPDATE omnia_telegram_updates SET lease_expires_at=clock_timestamp()-INTERVAL '1 second' WHERE update_id=%s",
            (update_id,),
        )
    assert main.claim_telegram_update(update_id, "worker-b") == "delivery_unknown"
    main.release_telegram_update(update_id, "worker-a")
    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute(
            "SELECT status, lease_owner FROM omnia_telegram_updates WHERE update_id=%s",
            (update_id,),
        ).fetchone()
    assert row == ("delivery_unknown", "worker-a")


def test_postgres_telegram_delivery_unknown_can_be_completed_after_provider_ack():
    update_id = new_update_id()
    assert main.claim_telegram_update(update_id, "worker-a") == "claimed"
    assert main.mark_telegram_delivery_unknown(update_id, "worker-a") is True
    assert main.complete_telegram_update(update_id, "worker-a") is True
    assert main.claim_telegram_update(update_id, "worker-b") == "completed"


def test_postgres_telegram_delivery_unknown_is_owner_fenced():
    update_id = new_update_id()
    assert main.claim_telegram_update(update_id, "worker-a") == "claimed"
    assert main.mark_telegram_delivery_unknown(update_id, "worker-a") is True
    assert main.complete_telegram_update(update_id, "worker-b") is False
    assert main.mark_telegram_delivery_unknown(update_id, "worker-b") is False
