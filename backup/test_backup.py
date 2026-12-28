import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backup import postgres_environment, required_env, sha256_file, verify_dump_archive


class BackupHelpersTests(unittest.TestCase):
    def test_postgres_environment_decodes_credentials_and_defaults_tls(self):
        env = postgres_environment(
            "postgresql://backup%40user:p%40ss%3Aword@db.example:6432/omnia%20prod"
        )
        self.assertEqual(env["PGHOST"], "db.example")
        self.assertEqual(env["PGPORT"], "6432")
        self.assertEqual(env["PGDATABASE"], "omnia prod")
        self.assertEqual(env["PGUSER"], "backup@user")
        self.assertEqual(env["PGPASSWORD"], "p@ss:word")
        self.assertEqual(env["PGSSLMODE"], "require")
        self.assertEqual(env["PGAPPNAME"], "omnia-logical-backup")

    def test_postgres_environment_uses_explicit_sslmode(self):
        env = postgres_environment(
            "postgres://u:p@db.example/omnia?sslmode=verify-full"
        )
        self.assertEqual(env["PGSSLMODE"], "verify-full")

    def test_postgres_environment_rejects_non_postgres_scheme(self):
        with self.assertRaisesRegex(ValueError, "valid PostgreSQL"):
            postgres_environment("https://example.com/db")

    def test_postgres_environment_requires_database_name(self):
        with self.assertRaisesRegex(ValueError, "database name"):
            postgres_environment("postgres://u:p@db.example/")

    def test_postgres_environment_requires_credentials(self):
        with self.assertRaisesRegex(ValueError, "username and password"):
            postgres_environment("postgres://db.example/omnia")

    def test_required_env_does_not_echo_secret_value(self):
        with patch.dict(os.environ, {"OMNIA_TEST_SECRET": "   "}):
            with self.assertRaisesRegex(RuntimeError, "OMNIA_TEST_SECRET"):
                required_env("OMNIA_TEST_SECRET")

    def test_sha256_file_streams_correct_digest(self):
        payload = b"omnia-backup-test" * 1000
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dump"
            path.write_bytes(payload)
            self.assertEqual(sha256_file(path), hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    unittest.main()


    def test_verify_dump_archive_uses_pg_restore_list(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dump"
            path.write_bytes(b"custom archive")
            with patch("backup.subprocess.run") as run:
                verify_dump_archive(path)
            args, kwargs = run.call_args
            self.assertEqual(args[0][:2], ["pg_restore", "--list"])
            self.assertEqual(args[0][2], str(path))
            self.assertTrue(kwargs["check"])
            self.assertEqual(kwargs["timeout"], 120)
