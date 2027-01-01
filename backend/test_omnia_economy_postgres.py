"""Real PostgreSQL integration tests for OMNIA ECONOMY transactional guarantees.

These tests run only against a disposable DATABASE_URL supplied by CI.
They create an isolated schema and never touch application/production data.
"""
import os
import uuid

import psycopg
import pytest

from omnia_economy_ledger import append_economic_event, ensure_economy_ledger_schema
from omnia_economy_payment_ledger_bridge import append_verified_order_payment
from omnia_economy_order_lifecycle import OrderState
from omnia_economy_order_store import (
    PostgresOrderPersistence,
    create_economy_order,
    ensure_economy_order_schema,
)


DATABASE_URL = os.getenv("DATABASE_URL", "")
pytestmark = pytest.mark.skipif(
    not DATABASE_URL, reason="requires disposable PostgreSQL DATABASE_URL"
)


@pytest.fixture
def economy_db():
    schema = "omnia_economy_test_" + uuid.uuid4().hex
    with psycopg.connect(DATABASE_URL, autocommit=True) as admin:
        admin.execute(f'CREATE SCHEMA "{schema}"')
    try:
        with psycopg.connect(
            DATABASE_URL, options=f'-c search_path="{schema}"'
        ) as conn:
            ensure_economy_order_schema(conn)
            ensure_economy_ledger_schema(conn)
        yield lambda: psycopg.connect(
            DATABASE_URL, options=f'-c search_path="{schema}"'
        )
    finally:
        with psycopg.connect(DATABASE_URL, autocommit=True) as admin:
            admin.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')


def create_awaiting_payment_order(connect, order_id="order-1", owner_id="owner-1"):
    with connect() as conn:
        state = create_economy_order(conn, order_id=order_id, owner_id=owner_id)
        store = PostgresOrderPersistence(conn)
        approval_required = {
            "approved", "in_progress", "work_submitted", "verified",
            "invoice_preparation_pending", "invoice_prepared", "awaiting_payment",
        }
        from omnia_economy_order_lifecycle import validate_transition
        for next_status in (
            "evaluated", "awaiting_owner_approval", "approved", "in_progress",
            "work_submitted", "verified", "invoice_preparation_pending",
            "invoice_prepared", "awaiting_payment",
        ):
            updated = validate_transition(
                state,
                owner_id=owner_id,
                expected_revision=state.revision,
                next_status=next_status,
                owner_approval_verified=next_status in approval_required,
            )
            assert store.commit_transition(
                state,
                updated,
                approval_id=("approval-" + next_status) if next_status in approval_required else None,
                approval_verifier=lambda *args: True,
                payment_evidence_id=None,
                payment_evidence_verifier=None,
            )
            state = updated
    return state


def test_postgres_order_payment_and_ledger_commit_atomically(economy_db):
    connect = economy_db
    state = create_awaiting_payment_order(connect)
    with connect() as conn:
        store = PostgresOrderPersistence(
            conn,
            payment_details_resolver=lambda *_: {
                "amount": "42.50",
                "currency": "EUR",
                "idempotency_key": "payment_order_1_v1",
                "metadata": {"provider": "test"},
            },
        )
        from omnia_economy_order_lifecycle import validate_transition
        paid = validate_transition(
            state, owner_id=state.owner_id, expected_revision=state.revision,
            next_status="paid", owner_approval_verified=True,
            payment_settlement_verified=True,
        )
        assert store.commit_transition(
            state, paid, approval_id="approval-paid",
            approval_verifier=lambda *_: True,
            payment_evidence_id="provider-receipt-1",
            payment_evidence_verifier=lambda *_: True,
        )

    with connect() as conn:
        order = conn.execute(
            "SELECT status, revision FROM omnia_economy_orders WHERE order_id=%s",
            (state.order_id,),
        ).fetchone()
        receipt = conn.execute(
            "SELECT event_type, amount, currency, reference "
            "FROM omnia_economy_ledger WHERE owner_id=%s",
            (state.owner_id,),
        ).fetchone()
        history_count = conn.execute(
            "SELECT COUNT(*) FROM omnia_economy_order_events WHERE order_id=%s",
            (state.order_id,),
        ).fetchone()[0]
    assert order == ("paid", paid.revision)
    assert receipt == ("payment_received", 42.50, "EUR", "provider-receipt-1")
    assert history_count == paid.revision + 1


def test_postgres_rejected_payment_evidence_rolls_back_order_and_ledger(economy_db):
    connect = economy_db
    state = create_awaiting_payment_order(connect)
    with connect() as conn:
        store = PostgresOrderPersistence(
            conn,
            payment_details_resolver=lambda *_: {
                "amount": "12.00",
                "currency": "EUR",
                "idempotency_key": "payment_order_2_v1",
            },
        )
        from omnia_economy_order_lifecycle import validate_transition
        paid = validate_transition(
            state, owner_id=state.owner_id, expected_revision=state.revision,
            next_status="paid", owner_approval_verified=True,
            payment_settlement_verified=True,
        )
        assert store.commit_transition(
            state, paid, approval_id="approval-paid",
            approval_verifier=lambda *_: True,
            payment_evidence_id="unverified-receipt",
            payment_evidence_verifier=lambda *_: False,
        ) is False

    with connect() as conn:
        order = conn.execute(
            "SELECT status, revision FROM omnia_economy_orders WHERE order_id=%s",
            (state.order_id,),
        ).fetchone()
        receipts = conn.execute(
            "SELECT COUNT(*) FROM omnia_economy_ledger WHERE owner_id=%s",
            (state.owner_id,),
        ).fetchone()[0]
        history_count = conn.execute(
            "SELECT COUNT(*) FROM omnia_economy_order_events WHERE order_id=%s",
            (state.order_id,),
        ).fetchone()[0]
    assert order == ("awaiting_payment", state.revision)
    assert receipts == 0
    assert history_count == state.revision + 1


def test_postgres_economy_ledger_rejects_update_delete_and_truncate(economy_db):
    connect = economy_db
    with connect() as conn:
        append_economic_event(
            conn, owner_id="owner-1", event_type="expense_recorded",
            amount="1.25", currency="EUR",
            idempotency_key="expense_event_0001",
        )

    for statement in (
        "UPDATE omnia_economy_ledger SET amount=99",
        "DELETE FROM omnia_economy_ledger",
        "TRUNCATE omnia_economy_ledger",
    ):
        with connect() as conn:
            with pytest.raises(psycopg.errors.RaiseException):
                with conn.transaction():
                    conn.execute(statement)

    with connect() as conn:
        count = conn.execute("SELECT COUNT(*) FROM omnia_economy_ledger").fetchone()[0]
    assert count == 1


def test_postgres_ledger_rejects_same_payment_receipt_twice(economy_db):
    connect = economy_db
    with connect() as conn:
        append_verified_order_payment(
            conn, owner_id="owner-1", order_id="order-unique",
            payment_evidence_id="provider-receipt-unique",
            amount="9.99", currency="EUR",
            idempotency_key="payment_event_0001",
            verify_payment_evidence=lambda *_: True,
        )
    with connect() as conn:
        with pytest.raises(psycopg.errors.UniqueViolation):
            append_verified_order_payment(
                conn, owner_id="owner-1", order_id="order-unique-2",
                payment_evidence_id="provider-receipt-unique",
                amount="9.99", currency="EUR",
                idempotency_key="payment_event_0002",
                verify_payment_evidence=lambda *_: True,
            )
    with connect() as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM omnia_economy_ledger WHERE event_type='payment_received'"
        ).fetchone()[0]
    assert count == 1
