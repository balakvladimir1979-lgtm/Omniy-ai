#!/usr/bin/env python3
"""Create and verify a compressed PostgreSQL logical backup in S3-compatible storage."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import boto3
from botocore.config import Config


LOG = logging.getLogger("omnia.backup")


def required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Required environment variable is missing: {name}")
    return value


def postgres_environment(database_url: str) -> dict[str, str]:
    parsed = urlparse(database_url)
    if parsed.scheme not in {"postgres", "postgresql"} or not parsed.hostname:
        raise ValueError("DATABASE_URL must be a valid PostgreSQL connection URL")
    if not parsed.path or parsed.path == "/":
        raise ValueError("DATABASE_URL must include a database name")
    query = parse_qs(parsed.query)
    env = os.environ.copy()
    env.update({
        "PGHOST": parsed.hostname,
        "PGPORT": str(parsed.port or 5432),
        "PGDATABASE": unquote(parsed.path.lstrip("/")),
        "PGUSER": unquote(parsed.username or ""),
        "PGPASSWORD": unquote(parsed.password or ""),
        "PGSSLMODE": query.get("sslmode", ["require"])[0],
        "PGCONNECT_TIMEOUT": "20",
        "PGAPPNAME": "omnia-logical-backup",
    })
    if not env["PGUSER"] or not env["PGPASSWORD"]:
        raise ValueError("DATABASE_URL must include a username and password")
    return env


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_dump_archive(path: Path) -> None:
    """Ask pg_restore to parse the custom archive before any upload is attempted."""
    subprocess.run(
        ["pg_restore", "--list", str(path)],
        check=True,
        timeout=120,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )


def main() -> None:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    database_url = required_env("DATABASE_URL")
    endpoint = required_env("S3_ENDPOINT")
    bucket = required_env("S3_BUCKET")
    access_key = required_env("AWS_ACCESS_KEY_ID")
    secret_key = required_env("AWS_SECRET_ACCESS_KEY")
    region = os.getenv("AWS_DEFAULT_REGION", "us-east-1")
    addressing_style = os.getenv("S3_ADDRESSING_STYLE", "virtual")
    pg_env = postgres_environment(database_url)

    stamp = datetime.now(timezone.utc)
    key = f"postgres/{stamp:%Y/%m/%d}/omnia-{stamp:%Y%m%dT%H%M%SZ}.dump"
    client = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name=region,
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": addressing_style},
            retries={"max_attempts": 4, "mode": "standard"},
        ),
    )

    with tempfile.TemporaryDirectory(prefix="omnia-backup-") as temp_dir:
        dump_path = Path(temp_dir) / "omnia-postgres.dump"
        command = [
            "pg_dump",
            "--format=custom",
            "--no-owner",
            "--no-acl",
            "--compress=6",
            "--file",
            str(dump_path),
        ]
        LOG.info("Starting PostgreSQL logical backup")
        subprocess.run(command, env=pg_env, check=True, timeout=3600)
        digest = sha256_file(dump_path)
        size = dump_path.stat().st_size
        if size <= 0:
            raise RuntimeError("pg_dump produced an empty backup")
        verify_dump_archive(dump_path)

        LOG.info("Uploading backup object key=%s size_bytes=%d", key, size)
        client.upload_file(
            str(dump_path),
            bucket,
            key,
            ExtraArgs={
                "ContentType": "application/octet-stream",
                "Metadata": {
                    "sha256": digest,
                    "source": "omnia-postgresql",
                    "created_at": stamp.isoformat(),
                },
            },
        )
        head = client.head_object(Bucket=bucket, Key=key)
        if int(head.get("ContentLength", -1)) != size:
            raise RuntimeError("Uploaded backup size does not match local dump")
        remote_digest = head.get("Metadata", {}).get("sha256")
        if remote_digest != digest:
            raise RuntimeError("Uploaded backup checksum metadata does not match")

        manifest = {
            "format": "pg_dump_custom",
            "key": key,
            "created_at": stamp.isoformat(),
            "size_bytes": size,
            "sha256": digest,
            "verified": True,
        }
        manifest_key = key + ".json"
        client.put_object(
            Bucket=bucket,
            Key=manifest_key,
            Body=json.dumps(manifest, sort_keys=True).encode("utf-8"),
            ContentType="application/json",
        )
        LOG.info(
            "Backup completed and verified key=%s size_bytes=%d sha256=%s",
            key,
            size,
            digest,
        )


if __name__ == "__main__":
    main()
