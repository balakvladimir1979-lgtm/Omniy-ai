"""Disposable PostgreSQL integration test for the logical backup restore path."""
import os
import subprocess
import tempfile
import uuid
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import psycopg

from backup.backup import postgres_environment


def test_custom_dump_restores_into_a_separate_database():
    database_url = os.environ["DATABASE_URL"]
    parsed = urlsplit(database_url)
    assert parsed.scheme in {"postgres", "postgresql"}

    restore_database = "omnia_restore_" + uuid.uuid4().hex[:12]
    restore_url = urlunsplit(
        (parsed.scheme, parsed.netloc, "/" + restore_database, parsed.query, "")
    )
    source_env = postgres_environment(database_url)
    restore_env = postgres_environment(restore_url)
    marker = uuid.uuid4().hex
    payload = "OMNIA backup restore integration " + marker

    with psycopg.connect(database_url) as source:
        source.execute(
            "CREATE TABLE IF NOT EXISTS omnia_backup_restore_probe "
            "(id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )
        source.execute(
            "INSERT INTO omnia_backup_restore_probe (id, payload) VALUES (%s, %s)",
            (marker, payload),
        )

    with psycopg.connect(database_url, autocommit=True) as admin:
        admin.execute(f'CREATE DATABASE "{restore_database}"')

    try:
        with tempfile.TemporaryDirectory(prefix="omnia-restore-test-") as directory:
            dump_path = Path(directory) / "omnia-test.dump"
            subprocess.run(
                [
                    "pg_dump",
                    "--format=custom",
                    "--no-owner",
                    "--no-acl",
                    "--compress=6",
                    "--file",
                    str(dump_path),
                ],
                env=source_env,
                check=True,
                timeout=120,
                capture_output=True,
                text=True,
            )
            assert dump_path.is_file() and dump_path.stat().st_size > 0

            subprocess.run(
                [
                    "pg_restore",
                    "--exit-on-error",
                    "--no-owner",
                    "--no-acl",
                    "--dbname",
                    restore_database,
                    str(dump_path),
                ],
                env=restore_env,
                check=True,
                timeout=120,
                capture_output=True,
                text=True,
            )

            with psycopg.connect(restore_url) as restored:
                row = restored.execute(
                    "SELECT payload FROM omnia_backup_restore_probe WHERE id=%s",
                    (marker,),
                ).fetchone()
            assert row is not None
            assert row[0] == payload
    finally:
        with psycopg.connect(database_url, autocommit=True) as admin:
            admin.execute(f'DROP DATABASE IF EXISTS "{restore_database}" WITH (FORCE)')
