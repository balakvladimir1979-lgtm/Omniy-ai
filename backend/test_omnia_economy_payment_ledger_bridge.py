from unittest.mock import patch

import pytest

from omnia_economy_payment_ledger_bridge import append_verified_order_payment


def test_payment_event_is_appended_only_after_same_connection_evidence_check():
    conn = object()
    calls = []

    def verify(received_conn, owner_id, evidence_id, order_id):
        calls.append((received_conn, owner_id, evidence_id, order_id))
        return True

    expected = {"created": True, "event": {"id": 7}}
    with patch(
        "omnia_economy_payment_ledger_bridge._append_economic_event",
        return_value=expected,
    ) as append:
        result = append_verified_order_payment(
            conn,
            owner_id="owner-1",
            order_id="order-9",
            payment_evidence_id="provider-receipt-9",
            amount="42.50",
            currency="EUR",
            idempotency_key="payment_order_9_v1",
            verify_payment_evidence=verify,
        )

    assert result == expected
    assert calls == [(conn, "owner-1", "provider-receipt-9", "order-9")]
    append.assert_called_once()
    args = append.call_args.kwargs
    assert args["event_type"] == "payment_received"
    assert args["reference"] == "provider-receipt-9"
    assert args["metadata"]["order_id"] == "order-9"
    assert args["metadata"]["evidence_verified"] is True


def test_unverified_payment_never_reaches_ledger():
    conn = object()
    with patch("omnia_economy_payment_ledger_bridge._append_economic_event") as append:
        with pytest.raises(ValueError, match="economy_payment_evidence_rejected"):
            append_verified_order_payment(
                conn,
                owner_id="owner-1",
                order_id="order-9",
                payment_evidence_id="provider-receipt-9",
                amount="42.50",
                currency="EUR",
                idempotency_key="payment_order_9_v1",
                verify_payment_evidence=lambda *args: False,
            )
    append.assert_not_called()


@pytest.mark.parametrize(
    "updates,reason",
    [
        ({"owner_id": ""}, "economy_payment_owner_invalid"),
        ({"order_id": ""}, "economy_payment_order_invalid"),
        ({"payment_evidence_id": ""}, "economy_payment_evidence_required"),
        ({"verify_payment_evidence": None}, "economy_payment_verifier_required"),
        ({"metadata": []}, "economy_payment_metadata_invalid"),
    ],
)
def test_invalid_payment_context_fails_closed(updates, reason):
    args = {
        "conn": object(),
        "owner_id": "owner-1",
        "order_id": "order-9",
        "payment_evidence_id": "provider-receipt-9",
        "amount": "42.50",
        "currency": "EUR",
        "idempotency_key": "payment_order_9_v1",
        "verify_payment_evidence": lambda *args: True,
    }
    args.update(updates)
    with pytest.raises(ValueError, match=reason):
        append_verified_order_payment(**args)
