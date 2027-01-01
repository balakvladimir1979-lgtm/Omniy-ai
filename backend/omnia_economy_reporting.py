"""Deterministic reporting over verified OMNIA ECONOMY ledger events.

Only payment_received contributes to realized receipts. Estimates, completed
work and issued invoices are deliberately excluded until settlement is
independently verified and recorded. Payouts are transfers, not expenses.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import re
from typing import Any, Iterable, Mapping

_CURRENCY = re.compile(r"^[A-Z]{3}$")
_EVENT_TYPES = frozenset({
    "opportunity_estimated", "work_completed", "invoice_issued",
    "payment_received", "expense_recorded", "refund_recorded",
    "payout_recorded",
})


def _amount(value: Any) -> Decimal:
    if isinstance(value, (bool, float)):
        raise ValueError("economy_report_amount_invalid")
    try:
        result = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        raise ValueError("economy_report_amount_invalid") from None
    if not result.is_finite() or result <= 0:
        raise ValueError("economy_report_amount_invalid")
    return result


def summarize_realized_ledger_events(
    events: Iterable[Mapping[str, Any]], *, owner_id: str
) -> dict[str, Any]:
    """Summarize one owner's actual cash events, separated by currency.

    Forecasts, completed-but-unpaid work and invoices are not recognized as
    revenue. Payouts are reported separately and do not reduce operating
    contribution because they represent a transfer of funds, not a cost.
    """
    if not isinstance(owner_id, str) or not owner_id.strip() or len(owner_id) > 160:
        raise ValueError("economy_report_owner_invalid")

    totals: dict[str, dict[str, Decimal | int]] = {}
    seen_ids: set[str] = set()
    for event in events:
        if not isinstance(event, Mapping):
            raise ValueError("economy_report_event_invalid")
        if event.get("owner_id") != owner_id:
            raise ValueError("economy_report_owner_mismatch")
        event_id = event.get("id")
        if event_id is not None:
            marker = str(event_id)
            if not marker or marker in seen_ids:
                raise ValueError("economy_report_duplicate_event")
            seen_ids.add(marker)
        event_type = event.get("event_type")
        if not isinstance(event_type, str) or event_type not in _EVENT_TYPES:
            raise ValueError("economy_report_event_type_invalid")
        currency = event.get("currency")
        if not isinstance(currency, str) or not _CURRENCY.fullmatch(currency):
            raise ValueError("economy_report_currency_invalid")
        amount = _amount(event.get("amount"))

        bucket = totals.setdefault(currency, {
            "verified_receipts": Decimal("0"),
            "refunds": Decimal("0"),
            "operating_expenses": Decimal("0"),
            "payout_transfers": Decimal("0"),
            "receipt_events": 0,
            "refund_events": 0,
            "expense_events": 0,
            "payout_events": 0,
        })
        if event_type == "payment_received":
            bucket["verified_receipts"] += amount
            bucket["receipt_events"] += 1
        elif event_type == "refund_recorded":
            bucket["refunds"] += amount
            bucket["refund_events"] += 1
        elif event_type == "expense_recorded":
            bucket["operating_expenses"] += amount
            bucket["expense_events"] += 1
        elif event_type == "payout_recorded":
            bucket["payout_transfers"] += amount
            bucket["payout_events"] += 1
        # Estimates, completed work and invoices are intentionally excluded.

    result: dict[str, Any] = {}
    for currency, bucket in sorted(totals.items()):
        receipts = bucket["verified_receipts"]
        refunds = bucket["refunds"]
        expenses = bucket["operating_expenses"]
        result[currency] = {
            key: format(value, "f") if isinstance(value, Decimal) else value
            for key, value in bucket.items()
        }
        result[currency]["net_verified_revenue"] = format(receipts - refunds, "f")
        result[currency]["net_operating_contribution"] = format(
            receipts - refunds - expenses, "f"
        )
    return {
        "owner_id": owner_id,
        "basis": "verified_ledger_cash_events_only",
        "currencies": result,
    }
