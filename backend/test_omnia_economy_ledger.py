from decimal import Decimal

import pytest

from omnia_economy_ledger import (
    _event_fingerprint, _normalise_event, append_economic_event,
    ensure_economy_ledger_schema, list_economic_events,
)


BASE = {
    "owner_id": "owner-123",
    "event_type": "payment_received",
    "amount": "10.5000",
    "currency": "EUR",
    "idempotency_key": "ledger_event_12345",
    "reference": "receipt-42",
    "metadata": {"source": "manual_confirmation", "verified": True},
}


def test_event_normalization_and_fingerprint_are_deterministic():
    first = _normalise_event(**BASE)
    second = _normalise_event(**{**BASE, "amount": Decimal("10.5"), "metadata": {"verified": True, "source": "manual_confirmation"}})
    assert first["amount"] == "10.5"
    assert _event_fingerprint(first) == _event_fingerprint(second)


@pytest.mark.parametrize(
    "updates,reason",
    [
        ({"owner_id": ""}, "ledger_owner_invalid"),
        ({"event_type": "unknown"}, "ledger_event_type_invalid"),
        ({"event_type": []}, "ledger_event_type_invalid"),
        ({"amount": -1}, "ledger_amount_invalid"),
        ({"amount": float("nan")}, "ledger_amount_invalid"),
        ({"amount": "1.00001"}, "ledger_amount_precision_exceeded"),
        ({"amount": "10000000000000000"}, "ledger_amount_invalid"),
        ({"currency": "eur"}, "ledger_currency_invalid"),
        ({"idempotency_key": "short"}, "ledger_idempotency_key_invalid"),
        ({"reference": "x" * 257}, "ledger_reference_invalid"),
        ({"metadata": []}, "ledger_metadata_invalid"),
        ({"metadata": {"bad": float("nan")}}, "ledger_metadata_invalid"),
        ({"metadata": {"payload": "x" * 9000}}, "ledger_metadata_too_large"),
    ],
)
def test_invalid_events_fail_closed(updates, reason):
    with pytest.raises(ValueError, match=reason):
        _normalise_event(**{**BASE, **updates})


def test_amount_must_be_positive_and_boolean_is_not_a_number():
    for amount in ("0", True, "Infinity"):
        with pytest.raises(ValueError, match="ledger_amount_invalid"):
            _normalise_event(**{**BASE, "amount": amount})


def test_list_is_owner_scoped_and_limit_is_bounded():
    class Cursor:
        def __init__(self):
            self.query = None
            self.params = None
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def execute(self, query, params):
            self.query, self.params = query, params
        def fetchall(self):
            return [{"owner_id": "owner-123"}]

    class Connection:
        def cursor(self, **kwargs):
            self.last_cursor = Cursor()
            return self.last_cursor

    conn = Connection()
    rows = list_economic_events(conn, owner_id="owner-123", limit=20)
    assert rows == [{"owner_id": "owner-123"}]
    assert "WHERE owner_id=%s" in conn.last_cursor.query
    assert conn.last_cursor.params == ("owner-123", 20)
    with pytest.raises(ValueError, match="ledger_limit_invalid"):
        list_economic_events(conn, owner_id="owner-123", limit=201)


def test_payment_evidence_has_owner_scoped_unique_index():
    class Connection:
        def __init__(self):
            self.statements = []
        def execute(self, statement):
            self.statements.append(statement)

    conn = Connection()
    ensure_economy_ledger_schema(conn)
    statements = "\\n".join(conn.statements)
    assert "CREATE UNIQUE INDEX IF NOT EXISTS idx_omnia_economy_payment_evidence_unique" in statements
    assert "ON omnia_economy_ledger(owner_id, reference)" in statements
    assert "WHERE event_type = 'payment_received'" in statements


def test_payment_receipts_cannot_bypass_the_verified_payment_bridge():
    class Connection:
        def cursor(self, **kwargs):
            raise AssertionError("database write must not be attempted")

    with pytest.raises(ValueError, match="verified_payment_bridge_required"):
        append_economic_event(
            Connection(), owner_id="owner-123", event_type="payment_received",
            amount="10.00", currency="EUR",
            idempotency_key="payment_event_12345", reference="unverified-receipt",
        )
