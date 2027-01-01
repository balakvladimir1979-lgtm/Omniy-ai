"""Append-only PostgreSQL ledger primitives for OMNIA ECONOMY.

The caller owns the connection and transaction. This module never commits,
opens external payment services, issues invoices, or moves money.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import hashlib
import json
import re
from typing import Any, Mapping

from psycopg.rows import dict_row


_EVENT_TYPES = frozenset({
    "opportunity_estimated",
    "work_completed",
    "invoice_issued",
    "payment_received",
    "expense_recorded",
    "refund_recorded",
    "payout_recorded",
})
_CURRENCY = re.compile(r"^[A-Z]{3}$")
_IDEMPOTENCY_KEY = re.compile(r"^[A-Za-z0-9_-]{12,100}$")
_MAX_METADATA_BYTES = 8_192
_MAX_AMOUNT = Decimal("9999999999999999.9999")


def _canonical_amount(value: Any) -> str:
    if isinstance(value, (bool, float)):
        raise ValueError("ledger_amount_invalid")
    try:
        amount = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        raise ValueError("ledger_amount_invalid") from None
    if not amount.is_finite() or amount <= 0 or amount > _MAX_AMOUNT:
        raise ValueError("ledger_amount_invalid")
    if amount.as_tuple().exponent < -4:
        raise ValueError("ledger_amount_precision_exceeded")
    return format(amount.normalize(), "f")


def _normalise_event(
    *,
    owner_id: str,
    event_type: str,
    amount: Any,
    currency: str,
    idempotency_key: str,
    reference: str = "",
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not isinstance(owner_id, str) or not owner_id.strip() or len(owner_id) > 160:
        raise ValueError("ledger_owner_invalid")
    if not isinstance(event_type, str) or event_type not in _EVENT_TYPES:
        raise ValueError("ledger_event_type_invalid")
    if not isinstance(currency, str) or not _CURRENCY.fullmatch(currency):
        raise ValueError("ledger_currency_invalid")
    if not isinstance(idempotency_key, str) or not _IDEMPOTENCY_KEY.fullmatch(idempotency_key):
        raise ValueError("ledger_idempotency_key_invalid")
    if not isinstance(reference, str) or len(reference) > 256:
        raise ValueError("ledger_reference_invalid")
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, Mapping):
        raise ValueError("ledger_metadata_invalid")
    try:
        metadata_json = json.dumps(
            dict(metadata), ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        )
    except (TypeError, ValueError, RecursionError):
        raise ValueError("ledger_metadata_invalid") from None
    if len(metadata_json.encode("utf-8")) > _MAX_METADATA_BYTES:
        raise ValueError("ledger_metadata_too_large")
    return {
        "owner_id": owner_id.strip(),
        "event_type": event_type,
        "amount": _canonical_amount(amount),
        "currency": currency,
        "idempotency_key": idempotency_key,
        "reference": reference,
        "metadata_json": metadata_json,
    }


def _event_fingerprint(event: Mapping[str, Any]) -> str:
    payload = {
        "owner_id": event["owner_id"],
        "event_type": event["event_type"],
        "amount": event["amount"],
        "currency": event["currency"],
        "reference": event["reference"],
        "metadata": json.loads(event["metadata_json"]),
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def ensure_economy_ledger_schema(conn: Any) -> None:
    """Create the ledger and DB-enforced immutability inside caller transaction."""
    conn.execute("SELECT pg_advisory_xact_lock(1330790734, 9)")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS omnia_economy_ledger (
            id BIGSERIAL PRIMARY KEY,
            owner_id TEXT NOT NULL CHECK (length(owner_id) BETWEEN 1 AND 160),
            event_type TEXT NOT NULL CHECK (event_type IN (
                'opportunity_estimated','work_completed','invoice_issued',
                'payment_received','expense_recorded','refund_recorded',
                'payout_recorded'
            )),
            amount NUMERIC(20,4) NOT NULL CHECK (amount > 0),
            currency CHAR(3) NOT NULL CHECK (currency ~ '^[A-Z]{3}$'),
            idempotency_key TEXT NOT NULL UNIQUE
                CHECK (length(idempotency_key) BETWEEN 12 AND 100),
            payload_sha256 CHAR(64) NOT NULL CHECK (payload_sha256 ~ '^[a-f0-9]{64}$'),
            reference TEXT NOT NULL DEFAULT '' CHECK (length(reference) <= 256),
            metadata JSONB NOT NULL DEFAULT '{}'::jsonb
                CHECK (jsonb_typeof(metadata) = 'object'),
            created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_omnia_economy_ledger_owner_id
        ON omnia_economy_ledger(owner_id, id DESC)
    """)
    # A provider receipt may be recorded only once per owner, even if a
    # caller accidentally supplies a different idempotency key on retry.
    conn.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS idx_omnia_economy_payment_evidence_unique
        ON omnia_economy_ledger(owner_id, reference)
        WHERE event_type = 'payment_received'
    """)
    conn.execute("""
        CREATE OR REPLACE FUNCTION omnia_reject_economy_ledger_mutation()
        RETURNS trigger LANGUAGE plpgsql AS $fn$
        BEGIN
            RAISE EXCEPTION 'OMNIA economy ledger is append-only';
        END;
        $fn$
    """)
    conn.execute("""
        DROP TRIGGER IF EXISTS omnia_economy_ledger_immutable
        ON omnia_economy_ledger
    """)
    conn.execute("""
        CREATE TRIGGER omnia_economy_ledger_immutable
        BEFORE UPDATE OR DELETE ON omnia_economy_ledger
        FOR EACH STATEMENT EXECUTE FUNCTION omnia_reject_economy_ledger_mutation()
    """)
    conn.execute("""
        DROP TRIGGER IF EXISTS omnia_economy_ledger_no_truncate
        ON omnia_economy_ledger
    """)
    conn.execute("""
        CREATE TRIGGER omnia_economy_ledger_no_truncate
        BEFORE TRUNCATE ON omnia_economy_ledger
        FOR EACH STATEMENT EXECUTE FUNCTION omnia_reject_economy_ledger_mutation()
    """)


def _append_economic_event(
    conn: Any,
    *,
    owner_id: str,
    event_type: str,
    amount: Any,
    currency: str,
    idempotency_key: str,
    reference: str = "",
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Append one immutable event; identical retries return the original row.

    A reused idempotency key with a different payload is rejected. The caller
    must commit/rollback its transaction and must verify real-world receipts
    before recording payment_received or payout_recorded events.
    """
    event = _normalise_event(
        owner_id=owner_id,
        event_type=event_type,
        amount=amount,
        currency=currency,
        idempotency_key=idempotency_key,
        reference=reference,
        metadata=metadata,
    )
    fingerprint = _event_fingerprint(event)
    # Schema setup is an explicit one-time startup/migration step; never run
    # DDL or acquire a schema lock for each ledger write.
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            INSERT INTO omnia_economy_ledger
                (owner_id,event_type,amount,currency,idempotency_key,
                 payload_sha256,reference,metadata)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s::jsonb)
            ON CONFLICT (idempotency_key) DO NOTHING
            RETURNING id,owner_id,event_type,amount,currency,idempotency_key,
                      payload_sha256,reference,metadata,created_at
            """,
            (
                event["owner_id"], event["event_type"], event["amount"],
                event["currency"], event["idempotency_key"], fingerprint,
                event["reference"], event["metadata_json"],
            ),
        )
        row = cur.fetchone()
        if row is not None:
            return {"created": True, "event": row}
        cur.execute(
            """
            SELECT id,owner_id,event_type,amount,currency,idempotency_key,
                   payload_sha256,reference,metadata,created_at
            FROM omnia_economy_ledger
            WHERE idempotency_key=%s
            """,
            (event["idempotency_key"],),
        )
        existing = cur.fetchone()
    if existing is None:
        raise RuntimeError("ledger_idempotency_conflict_unresolved")
    if (
        existing["owner_id"] != event["owner_id"]
        or existing["payload_sha256"] != fingerprint
    ):
        raise ValueError("ledger_idempotency_key_payload_mismatch")
    return {"created": False, "event": existing}



def append_economic_event(
    conn: Any,
    *,
    owner_id: str,
    event_type: str,
    amount: Any,
    currency: str,
    idempotency_key: str,
    reference: str = "",
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Append a non-receipt event. Receipts must use the verified-payment bridge."""
    if event_type == "payment_received":
        raise ValueError("verified_payment_bridge_required")
    return _append_economic_event(
        conn,
        owner_id=owner_id,
        event_type=event_type,
        amount=amount,
        currency=currency,
        idempotency_key=idempotency_key,
        reference=reference,
        metadata=metadata,
    )


def list_economic_events(
    conn: Any, *, owner_id: str, limit: int = 100
) -> list[dict[str, Any]]:
    """Read only one owner's bounded ledger history."""
    if not isinstance(owner_id, str) or not owner_id.strip() or len(owner_id) > 160:
        raise ValueError("ledger_owner_invalid")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 200:
        raise ValueError("ledger_limit_invalid")
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            SELECT id,owner_id,event_type,amount,currency,idempotency_key,
                   payload_sha256,reference,metadata,created_at
            FROM omnia_economy_ledger
            WHERE owner_id=%s
            ORDER BY id DESC
            LIMIT %s
            """,
            (owner_id.strip(), limit),
        )
        return list(cur.fetchall())
