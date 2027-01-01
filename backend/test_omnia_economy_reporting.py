import pytest

from omnia_economy_reporting import summarize_realized_ledger_events


def event(event_id, kind, amount, currency="EUR", owner="owner-1"):
    return {
        "id": event_id, "owner_id": owner, "event_type": kind,
        "amount": amount, "currency": currency,
    }


def test_only_verified_receipts_count_as_revenue_and_payout_is_transfer():
    rows = [
        event(1, "opportunity_estimated", "900"),
        event(2, "work_completed", "500"),
        event(3, "invoice_issued", "500"),
        event(4, "payment_received", "120.25"),
        event(5, "refund_recorded", "20.25"),
        event(6, "expense_recorded", "30"),
        event(7, "payout_recorded", "10"),
    ]
    report = summarize_realized_ledger_events(rows, owner_id="owner-1")
    eur = report["currencies"]["EUR"]
    assert report["basis"] == "verified_ledger_cash_events_only"
    assert eur["verified_receipts"] == "120.25"
    assert eur["refunds"] == "20.25"
    assert eur["net_verified_revenue"] == "100.00"
    assert eur["operating_expenses"] == "30"
    assert eur["net_operating_contribution"] == "70.00"
    assert eur["payout_transfers"] == "10"


def test_currencies_are_never_converted_or_combined():
    report = summarize_realized_ledger_events([
        event(1, "payment_received", "10", "EUR"),
        event(2, "payment_received", "20", "USD"),
    ], owner_id="owner-1")
    assert set(report["currencies"]) == {"EUR", "USD"}
    assert report["currencies"]["EUR"]["net_verified_revenue"] == "10"
    assert report["currencies"]["USD"]["net_verified_revenue"] == "20"


@pytest.mark.parametrize("rows,reason", [
    ([event(1, "payment_received", "1", owner="other")], "economy_report_owner_mismatch"),
    ([event(1, "payment_received", "1"), event(1, "expense_recorded", "1")], "economy_report_duplicate_event"),
    ([event(1, "mystery", "1")], "economy_report_event_type_invalid"),
    ([{**event(1, "payment_received", "1"), "event_type": []}], "economy_report_event_type_invalid"),
    ([event(1, "payment_received", "1", "eur")], "economy_report_currency_invalid"),
    ([event(1, "payment_received", "-1")], "economy_report_amount_invalid"),
    ([event(1, "payment_received", 1.25)], "economy_report_amount_invalid"),
])
def test_invalid_or_mixed_events_fail_closed(rows, reason):
    with pytest.raises(ValueError, match=reason):
        summarize_realized_ledger_events(rows, owner_id="owner-1")


def test_empty_ledger_is_a_zero_activity_report():
    assert summarize_realized_ledger_events([], owner_id="owner-1") == {
        "owner_id": "owner-1",
        "basis": "verified_ledger_cash_events_only",
        "currencies": {},
    }
