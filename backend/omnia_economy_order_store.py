"""PostgreSQL order persistence with transactional approval and ledger writes.

The connection and schema are supplied by the application. This adapter owns
one transaction per state transition and commits order state, append-only
order history, owner approval consumption and verified payment ledger event
as one unit. It never contacts a payment provider or moves money itself.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping

from psycopg.rows import dict_row

from omnia_economy_payment_ledger_bridge import append_verified_order_payment
from omnia_economy_order_lifecycle import OrderState, OrderTransitionError, validate_transition


_ORDER_STATUSES = (
    "discovered", "evaluated", "awaiting_owner_approval", "approved",
    "in_progress", "work_submitted", "verified", "revision_required",
    "invoice_preparation_pending", "invoice_prepared", "awaiting_payment",
    "paid", "payment_disputed", "rejected", "cancelled",
)

_APPROVAL_REQUIRED = frozenset({
    "approved", "in_progress", "work_submitted", "verified",
    "invoice_preparation_pending", "invoice_prepared",
    "awaiting_payment", "paid", "cancelled", "payment_disputed",
})


class _AbortTransition(Exception):
    pass


PaymentDetailsResolver = Callable[[Any, str, str, str], Mapping[str, Any]]


def ensure_economy_order_schema(conn: Any) -> None:
    """Create mutable current-state and immutable transition-history tables.

    Run as an explicit migration/startup operation, not per state transition.
    The caller owns the surrounding schema transaction.
    """
    statuses = ",".join("'" + value + "'" for value in _ORDER_STATUSES)
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS omnia_economy_orders (
            order_id TEXT PRIMARY KEY CHECK (length(order_id) BETWEEN 1 AND 160),
            owner_id TEXT NOT NULL CHECK (length(owner_id) BETWEEN 1 AND 160),
            status TEXT NOT NULL CHECK (status IN ({statuses})),
            revision BIGINT NOT NULL DEFAULT 0 CHECK (revision >= 0),
            created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS omnia_economy_order_events (
            id BIGSERIAL PRIMARY KEY,
            order_id TEXT NOT NULL REFERENCES omnia_economy_orders(order_id),
            owner_id TEXT NOT NULL,
            previous_status TEXT NOT NULL DEFAULT '',
            next_status TEXT NOT NULL,
            revision BIGINT NOT NULL CHECK (revision >= 0),
            payment_evidence_id TEXT NOT NULL DEFAULT '',
            created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
            UNIQUE(order_id, revision)
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_omnia_economy_order_events_owner
        ON omnia_economy_order_events(owner_id, id DESC)
    """)
    conn.execute("""
        CREATE OR REPLACE FUNCTION omnia_reject_order_event_mutation()
        RETURNS trigger LANGUAGE plpgsql AS $fn$
        BEGIN
            RAISE EXCEPTION 'OMNIA order history is append-only';
        END;
        $fn$
    """)
    conn.execute("""
        DROP TRIGGER IF EXISTS omnia_order_events_immutable
        ON omnia_economy_order_events
    """)
    conn.execute("""
        CREATE TRIGGER omnia_order_events_immutable
        BEFORE UPDATE OR DELETE ON omnia_economy_order_events
        FOR EACH STATEMENT EXECUTE FUNCTION omnia_reject_order_event_mutation()
    """)
    conn.execute("""
        DROP TRIGGER IF EXISTS omnia_order_events_no_truncate
        ON omnia_economy_order_events
    """)
    conn.execute("""
        CREATE TRIGGER omnia_order_events_no_truncate
        BEFORE TRUNCATE ON omnia_economy_order_events
        FOR EACH STATEMENT EXECUTE FUNCTION omnia_reject_order_event_mutation()
    """)


def create_economy_order(conn: Any, *, order_id: str, owner_id: str) -> OrderState:
    """Create a new discovered order and its initial immutable history event."""
    if not isinstance(order_id, str) or not order_id.strip() or len(order_id) > 160:
        raise ValueError("economy_order_id_invalid")
    if not isinstance(owner_id, str) or not owner_id.strip() or len(owner_id) > 160:
        raise ValueError("economy_order_owner_invalid")
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            INSERT INTO omnia_economy_orders(order_id, owner_id, status, revision)
            VALUES (%s, %s, 'discovered', 0)
            RETURNING order_id, owner_id, status, revision
            """,
            (order_id.strip(), owner_id.strip()),
        )
        row = cur.fetchone()
        if row is None:
            raise RuntimeError("economy_order_create_failed")
        cur.execute(
            """
            INSERT INTO omnia_economy_order_events
                (order_id, owner_id, previous_status, next_status, revision)
            VALUES (%s, %s, '', 'discovered', 0)
            """,
            (order_id.strip(), owner_id.strip()),
        )
    return OrderState(row["order_id"], row["owner_id"], row["status"], row["revision"])


class PostgresOrderPersistence:
    """Transactional adapter implementing the order service persistence port."""

    def __init__(
        self,
        conn: Any,
        *,
        payment_details_resolver: PaymentDetailsResolver | None = None,
    ) -> None:
        self._conn = conn
        self._payment_details_resolver = payment_details_resolver

    def commit_transition(
        self,
        expected: OrderState,
        updated: OrderState,
        *,
        approval_id: str | None,
        approval_verifier: Callable[..., bool],
        payment_evidence_id: str | None,
        payment_evidence_verifier: Callable[..., bool] | None,
    ) -> bool:
        """Atomically authorize, append payment cash, CAS state and record history."""
        if (
            not isinstance(expected, OrderState)
            or not isinstance(updated, OrderState)
            or updated.order_id != expected.order_id
            or updated.owner_id != expected.owner_id
            or updated.revision != expected.revision + 1
            or updated.status not in _ORDER_STATUSES
        ):
            return False
        if updated.status in _APPROVAL_REQUIRED and not approval_id:
            return False
        if not callable(approval_verifier):
            return False
        try:
            candidate = validate_transition(
                expected,
                owner_id=expected.owner_id,
                expected_revision=expected.revision,
                next_status=updated.status,
                owner_approval_verified=(approval_id is not None),
                payment_settlement_verified=(updated.status == "paid"),
            )
        except OrderTransitionError:
            return False
        if candidate != updated:
            return False

        try:
            with self._conn.transaction():
                with self._conn.cursor(row_factory=dict_row) as cur:
                    cur.execute(
                        """
                        SELECT owner_id, status, revision
                        FROM omnia_economy_orders
                        WHERE order_id=%s
                        FOR UPDATE
                        """,
                        (expected.order_id,),
                    )
                    row = cur.fetchone()
                    if (
                        row is None
                        or row["owner_id"] != expected.owner_id
                        or row["owner_id"] != updated.owner_id
                        or row["status"] != expected.status
                        or row["revision"] != expected.revision
                    ):
                        raise _AbortTransition()

                    if approval_id is not None and approval_verifier(
                        self._conn,
                        expected.owner_id,
                        approval_id,
                        expected.order_id,
                        updated.status,
                        expected.revision,
                    ) is not True:
                        raise _AbortTransition()

                    if updated.status == "paid":
                        if (
                            not payment_evidence_id
                            or not callable(payment_evidence_verifier)
                            or not callable(self._payment_details_resolver)
                        ):
                            raise _AbortTransition()
                        details = self._payment_details_resolver(
                            self._conn,
                            expected.owner_id,
                            payment_evidence_id,
                            expected.order_id,
                        )
                        if not isinstance(details, Mapping):
                            raise _AbortTransition()
                        try:
                            append_verified_order_payment(
                                self._conn,
                                owner_id=expected.owner_id,
                                order_id=expected.order_id,
                                payment_evidence_id=payment_evidence_id,
                                amount=details.get("amount"),
                                currency=details.get("currency"),
                                idempotency_key=details.get("idempotency_key"),
                                verify_payment_evidence=payment_evidence_verifier,
                                metadata=details.get("metadata"),
                            )
                        except ValueError:
                            # Invalid or rejected settlement evidence/details must
                            # abort the whole transaction, not escape after partially
                            # changing the order or be mistaken for a paid order.
                            raise _AbortTransition() from None

                    cur.execute(
                        """
                        UPDATE omnia_economy_orders
                        SET status=%s, revision=%s, updated_at=clock_timestamp()
                        WHERE order_id=%s AND owner_id=%s
                          AND status=%s AND revision=%s
                        RETURNING order_id
                        """,
                        (
                            updated.status, updated.revision, expected.order_id,
                            expected.owner_id, expected.status, expected.revision,
                        ),
                    )
                    if cur.fetchone() is None:
                        raise _AbortTransition()
                    cur.execute(
                        """
                        INSERT INTO omnia_economy_order_events
                            (order_id, owner_id, previous_status, next_status,
                             revision, payment_evidence_id)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (
                            expected.order_id, expected.owner_id, expected.status,
                            updated.status, updated.revision,
                            payment_evidence_id or "",
                        ),
                    )
            return True
        except _AbortTransition:
            return False
