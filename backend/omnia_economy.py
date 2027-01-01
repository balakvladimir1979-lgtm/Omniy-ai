"""Offline-first economic decision primitives for OMNIA ECONOMY.

This module only evaluates proposed work and classifies action risk. It does
not contact marketplaces, execute work, issue invoices, accept contracts,
spend funds, or receive/payout money. Callers must obtain owner approval and
use a separately audited execution adapter for any external side effect.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import re
from typing import Any


_CURRENCY = re.compile(r"^[A-Z]{3}$")
_ACTION_POLICIES = {
    "opportunity.search": "read_only",
    "opportunity.evaluate": "read_only",
    "work.prepare": "owner_approval",
    "work.execute": "owner_approval",
    "invoice.prepare": "owner_approval",
    "invoice.issue": "owner_approval",
    "payment.request": "owner_approval",
    # These require a separately reviewed legal/financial integration and
    # remain unavailable in this foundation.
    "contract.accept": "deny",
    "funds.spend": "deny",
    "payout.execute": "deny",
    "financial.trade": "deny",
}


def _amount(value: Any, field: str) -> Decimal:
    """Parse exact decimal input; floats are rejected to avoid binary rounding."""
    if isinstance(value, bool) or isinstance(value, float):
        raise ValueError(f"{field}_invalid")
    try:
        result = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        raise ValueError(f"{field}_invalid") from None
    if not result.is_finite() or result < 0:
        raise ValueError(f"{field}_invalid")
    return result


def classify_economic_action(action_id: str) -> dict[str, Any]:
    """Return a fail-closed policy classification; never perform an action."""
    if not isinstance(action_id, str) or len(action_id) > 80:
        return {"allowed": False, "policy": "deny", "reason": "action_invalid"}
    policy = _ACTION_POLICIES.get(action_id)
    if policy is None:
        return {"allowed": False, "policy": "deny", "reason": "action_not_registered"}
    if policy == "deny":
        return {"allowed": False, "policy": policy, "reason": "financial_action_prohibited"}
    if policy == "owner_approval":
        return {"allowed": False, "policy": policy, "reason": "owner_approval_required"}
    return {"allowed": True, "policy": policy, "reason": "read_only_action"}


def evaluate_opportunity(
    *,
    gross_revenue: Any,
    direct_costs: Any,
    compute_costs: Any,
    overhead_costs: Any,
    tax_reserve: Any = "0",
    currency: str,
    minimum_profit: Any = "0",
    minimum_margin_percent: Any = "0",
) -> dict[str, str | bool]:
    """Evaluate a quoted opportunity using caller-supplied amounts only.

    Tax reserve is an explicit estimate, not tax advice or a calculated tax
    liability. Currency conversion, payment fees and uncertainty buffers must
    be included by the caller in costs/reserves before evaluation.
    """
    if not isinstance(currency, str) or not _CURRENCY.fullmatch(currency):
        raise ValueError("currency_invalid")

    revenue = _amount(gross_revenue, "gross_revenue")
    direct = _amount(direct_costs, "direct_costs")
    compute = _amount(compute_costs, "compute_costs")
    overhead = _amount(overhead_costs, "overhead_costs")
    taxes = _amount(tax_reserve, "tax_reserve")
    profit_floor = _amount(minimum_profit, "minimum_profit")
    margin_floor = _amount(minimum_margin_percent, "minimum_margin_percent")
    if revenue <= 0:
        raise ValueError("gross_revenue_must_be_positive")
    if margin_floor > 100:
        raise ValueError("minimum_margin_percent_invalid")

    total_costs = direct + compute + overhead + taxes
    expected_profit = revenue - total_costs
    margin_percent = (expected_profit / revenue) * Decimal("100")
    viable = expected_profit >= profit_floor and margin_percent >= margin_floor

    return {
        "currency": currency,
        "gross_revenue": str(revenue),
        "total_costs": str(total_costs),
        "expected_profit": str(expected_profit),
        "expected_margin_percent": str(margin_percent.quantize(Decimal("0.01"))),
        "viable": viable,
        "decision": "owner_review" if viable else "decline_or_reprice",
        "execution_authorized": False,
        "owner_approval_required": True,
    }
