from contextlib import contextmanager
from unittest.mock import patch

from omnia_economy_order_lifecycle import OrderState
from omnia_economy_order_store import PostgresOrderPersistence


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn
        self.row = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, query, params=()):
        q = " ".join(query.split())
        self.conn.sql.append((q, params))
        if q.startswith("SELECT owner_id, status, revision"):
            self.row = dict(self.conn.order)
        elif q.startswith("UPDATE omnia_economy_orders"):
            status, revision, order_id, owner_id, old_status, old_revision = params
            if (
                self.conn.order["order_id"] == order_id
                and self.conn.order["owner_id"] == owner_id
                and self.conn.order["status"] == old_status
                and self.conn.order["revision"] == old_revision
            ):
                self.conn.order["status"] = status
                self.conn.order["revision"] = revision
                self.row = {"order_id": order_id}
            else:
                self.row = None
        else:
            self.row = None

    def fetchone(self):
        return self.row


class FakeConnection:
    def __init__(self, order):
        self.order = dict(order)
        self.sql = []
        self.in_transaction = False
        self.rolled_back = False

    @contextmanager
    def transaction(self):
        self.in_transaction = True
        original = dict(self.order)
        try:
            yield
        except Exception:
            self.order = original
            self.rolled_back = True
            raise
        finally:
            self.in_transaction = False

    def cursor(self, **kwargs):
        return FakeCursor(self)


def test_order_transition_uses_locked_row_and_compare_and_swap():
    conn = FakeConnection({
        "order_id": "o1", "owner_id": "owner", "status": "discovered", "revision": 0,
    })
    store = PostgresOrderPersistence(conn)
    expected = OrderState("o1", "owner", "discovered", 0)
    updated = OrderState("o1", "owner", "evaluated", 1)
    assert store.commit_transition(
        expected, updated, approval_id=None,
        approval_verifier=lambda *args: False,
        payment_evidence_id=None, payment_evidence_verifier=None,
    ) is True
    assert conn.order["status"] == "evaluated"
    assert conn.order["revision"] == 1
    assert any("FOR UPDATE" in query for query, _ in conn.sql)
    assert any("INSERT INTO omnia_economy_order_events" in query for query, _ in conn.sql)


def test_owner_approval_is_verified_with_same_transaction_connection():
    conn = FakeConnection({
        "order_id": "o1", "owner_id": "owner", "status": "approved", "revision": 2,
    })
    seen = []
    def verify(tx, owner, approval, order, status, revision):
        seen.append((tx, owner, approval, order, status, revision, tx.in_transaction))
        return True
    store = PostgresOrderPersistence(conn)
    assert store.commit_transition(
        OrderState("o1", "owner", "approved", 2),
        OrderState("o1", "owner", "in_progress", 3),
        approval_id="approval-1", approval_verifier=verify,
        payment_evidence_id=None, payment_evidence_verifier=None,
    )
    assert seen == [(conn, "owner", "approval-1", "o1", "in_progress", 2, True)]


def test_paid_transition_verifies_and_appends_ledger_inside_same_transaction():
    conn = FakeConnection({
        "order_id": "o1", "owner_id": "owner", "status": "awaiting_payment", "revision": 4,
    })
    details_seen = []
    def resolve(tx, owner, evidence, order):
        details_seen.append((tx, owner, evidence, order, tx.in_transaction))
        return {"amount": "12.30", "currency": "EUR", "idempotency_key": "payment_order_o1_v1"}
    def verify(tx, owner, evidence, order):
        return tx is conn and owner == "owner" and evidence == "receipt-1" and order == "o1"
    store = PostgresOrderPersistence(conn, payment_details_resolver=resolve)
    with patch("omnia_economy_order_store.append_verified_order_payment") as append:
        ok = store.commit_transition(
            OrderState("o1", "owner", "awaiting_payment", 4),
            OrderState("o1", "owner", "paid", 5),
            approval_id="approval-2", approval_verifier=lambda *args: True,
            payment_evidence_id="receipt-1", payment_evidence_verifier=verify,
        )
    assert ok is True
    assert details_seen == [(conn, "owner", "receipt-1", "o1", True)]
    append.assert_called_once()
    assert append.call_args.args[0] is conn
    assert append.call_args.kwargs["verify_payment_evidence"] is verify
    assert conn.order["status"] == "paid"


def test_rejected_approval_rolls_back_and_does_not_change_order():
    conn = FakeConnection({
        "order_id": "o1", "owner_id": "owner", "status": "approved", "revision": 2,
    })
    store = PostgresOrderPersistence(conn)
    ok = store.commit_transition(
        OrderState("o1", "owner", "approved", 2),
        OrderState("o1", "owner", "in_progress", 3),
        approval_id="bad", approval_verifier=lambda *args: False,
        payment_evidence_id=None, payment_evidence_verifier=None,
    )
    assert ok is False
    assert conn.rolled_back is True
    assert conn.order["status"] == "approved"
    assert conn.order["revision"] == 2


def test_stale_or_wrong_owner_order_is_rejected_before_verifier():
    conn = FakeConnection({
        "order_id": "o1", "owner_id": "owner", "status": "discovered", "revision": 7,
    })
    called = []
    store = PostgresOrderPersistence(conn)
    ok = store.commit_transition(
        OrderState("o1", "other", "discovered", 7),
        OrderState("o1", "other", "evaluated", 8),
        approval_id="approval", approval_verifier=lambda *args: called.append(args) or True,
        payment_evidence_id=None, payment_evidence_verifier=None,
    )
    assert ok is False
    assert called == []

def test_store_rejects_missing_approval_even_if_called_directly():
    conn = FakeConnection({
        "order_id": "o1", "owner_id": "owner", "status": "approved", "revision": 2,
    })
    called = []
    store = PostgresOrderPersistence(conn)
    ok = store.commit_transition(
        OrderState("o1", "owner", "approved", 2),
        OrderState("o1", "owner", "in_progress", 3),
        approval_id=None, approval_verifier=lambda *args: called.append(args) or True,
        payment_evidence_id=None, payment_evidence_verifier=None,
    )
    assert ok is False
    assert called == []
    assert conn.sql == []


def test_store_rejects_nonsequential_revision_before_opening_transaction():
    conn = FakeConnection({
        "order_id": "o1", "owner_id": "owner", "status": "discovered", "revision": 0,
    })
    store = PostgresOrderPersistence(conn)
    ok = store.commit_transition(
        OrderState("o1", "owner", "discovered", 0),
        OrderState("o1", "owner", "evaluated", 2),
        approval_id=None, approval_verifier=lambda *args: True,
        payment_evidence_id=None, payment_evidence_verifier=None,
    )
    assert ok is False
    assert conn.sql == []


def test_store_rejects_illegal_state_jump_even_if_revision_matches():
    conn = FakeConnection({
        "order_id": "o1", "owner_id": "owner", "status": "discovered", "revision": 0,
    })
    store = PostgresOrderPersistence(conn)
    ok = store.commit_transition(
        OrderState("o1", "owner", "discovered", 0),
        OrderState("o1", "owner", "paid", 1),
        approval_id="approval", approval_verifier=lambda *args: True,
        payment_evidence_id="receipt", payment_evidence_verifier=lambda *args: True,
    )
    assert ok is False
    assert conn.sql == []

