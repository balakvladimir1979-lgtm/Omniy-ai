"""PostgreSQL integration tests for the shared rate limiter.

Run with DATABASE_URL pointing at an isolated disposable PostgreSQL database.
"""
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
def isolated_rate_limit_table():
    main.DATABASE_URL = DATABASE_URL
    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS omnia_rate_limits (
                bucket_key TEXT PRIMARY KEY,
                window_started_at TIMESTAMPTZ NOT NULL,
                request_count BIGINT NOT NULL CHECK (request_count >= 0)
            )
        """)
        conn.execute("TRUNCATE TABLE omnia_rate_limits")
    main._rate_limit_schema_ready = True
    main._last_rate_limit_cleanup = time.monotonic()
    yield
    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute("TRUNCATE TABLE omnia_rate_limits")



def test_postgres_rate_limit_bootstraps_its_schema():
    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute("DROP TABLE IF EXISTS omnia_rate_limits")
    main._rate_limit_schema_ready = False

    main.enforce_rate_limit(f"integration-schema:{uuid.uuid4()}", 2, 30)

    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute("""
            SELECT to_regclass('public.omnia_rate_limits')
        """).fetchone()
    assert row[0] == "omnia_rate_limits"
    main._rate_limit_schema_ready = True


def test_postgres_rate_limit_is_atomic_under_concurrent_requests():
    key = f"integration-concurrency:{uuid.uuid4()}"
    limit = 12
    request_count = 64

    def attempt(_):
        try:
            main.enforce_rate_limit(key, limit, 30)
            return True
        except main.HTTPException as exc:
            if exc.status_code == 429:
                return False
            raise

    with ThreadPoolExecutor(max_workers=16) as pool:
        accepted = list(pool.map(attempt, range(request_count)))

    assert sum(accepted) == limit
    bucket_key = __import__("hashlib").sha256(key.encode()).hexdigest()
    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute(
            "SELECT request_count FROM omnia_rate_limits WHERE bucket_key = %s",
            (bucket_key,),
        ).fetchone()
    assert row[0] == request_count


def test_postgres_rate_limit_resets_after_window_expires():
    key = f"integration-window:{uuid.uuid4()}"
    main.enforce_rate_limit(key, 1, 1)
    with pytest.raises(main.HTTPException) as blocked:
        main.enforce_rate_limit(key, 1, 1)
    assert blocked.value.status_code == 429

    time.sleep(1.15)
    main.enforce_rate_limit(key, 1, 1)
    bucket_key = __import__("hashlib").sha256(key.encode()).hexdigest()
    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute(
            "SELECT request_count FROM omnia_rate_limits WHERE bucket_key = %s",
            (bucket_key,),
        ).fetchone()
    assert row[0] == 1
