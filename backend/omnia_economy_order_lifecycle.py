"""Fail-closed order lifecycle contract for OMNIA ECONOMY.

This module is deliberately pure: it validates proposed state transitions and
never executes work, accepts contracts, issues invoices, verifies payments or
moves money. Runtime callers must persist transitions transactionally and
obtain a fresh, action-bound owner approval before any side effect.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet


class OrderTransitionError(ValueError):
    """Raised when an order transition violates the lifecycle contract."""


@dataclass(frozen=True)
class OrderState:
    order_id: str
    owner_id: str
    status: str
    revision: int = 0


# Transitions are intentionally explicit. There is no transition that accepts
# a contract, spends funds, issues a payment or releases a payout.
_ALLOWED: dict[str, FrozenSet[str]] = {
    "discovered": frozenset({"evaluated", "rejected"}),
    "evaluated": frozenset({"awaiting_owner_approval", "rejected"}),
    "awaiting_owner_approval": frozenset({"approved", "rejected"}),
    "approved": frozenset({"in_progress", "cancelled"}),
    "in_progress": frozenset({"work_submitted", "cancelled"}),
    "work_submitted": frozenset({"verified", "revision_required"}),
    "revision_required": frozenset({"in_progress", "cancelled"}),
    "verified": frozenset({"invoice_preparation_pending"}),
    "invoice_preparation_pending": frozenset({"invoice_prepared"}),
    "invoice_prepared": frozenset({"awaiting_payment"}),
    "awaiting_payment": frozenset({"paid", "payment_disputed"}),
    "payment_disputed": frozenset({"awaiting_payment", "cancelled"}),
    "paid": frozenset(),
    "rejected": frozenset(),
    "cancelled": frozenset(),
}

# Any transition into or out of a work/invoice/payment-sensitive state must be
# separately authorized by the caller's action-governance layer.
_OWNER_APPROVAL_REQUIRED: FrozenSet[tuple[str, str]] = frozenset({
    ("awaiting_owner_approval", "approved"),
    ("approved", "in_progress"),
    ("revision_required", "in_progress"),
    ("approved", "cancelled"),
    ("in_progress", "cancelled"),
    ("revision_required", "cancelled"),
    ("awaiting_payment", "payment_disputed"),
    ("payment_disputed", "awaiting_payment"),
    ("payment_disputed", "cancelled"),
    ("in_progress", "work_submitted"),
    ("work_submitted", "verified"),
    ("verified", "invoice_preparation_pending"),
    ("invoice_preparation_pending", "invoice_prepared"),
    ("invoice_prepared", "awaiting_payment"),
    ("awaiting_payment", "paid"),
})


def validate_transition(
    current: OrderState,
    *,
    owner_id: str,
    expected_revision: int,
    next_status: str,
    owner_approval_verified: bool = False,
    payment_settlement_verified: bool = False,
) -> OrderState:
    """Return the next immutable state; does not persist or execute anything."""
    if not isinstance(current, OrderState):
        raise OrderTransitionError("invalid_current_state")
    if not current.order_id or not current.owner_id or owner_id != current.owner_id:
        raise OrderTransitionError("owner_scope_mismatch")
    if expected_revision != current.revision:
        raise OrderTransitionError("stale_order_revision")
    if next_status not in _ALLOWED.get(current.status, frozenset()):
        raise OrderTransitionError("transition_not_allowed")
    if (current.status, next_status) in _OWNER_APPROVAL_REQUIRED and not owner_approval_verified:
        raise OrderTransitionError("owner_approval_required")
    if current.status == "awaiting_payment" and next_status == "paid" and not payment_settlement_verified:
        raise OrderTransitionError("verified_payment_evidence_required")
    return OrderState(
        order_id=current.order_id,
        owner_id=current.owner_id,
        status=next_status,
        revision=current.revision + 1,
    )


def allowed_next_statuses(status: str) -> tuple[str, ...]:
    """Expose a stable, sorted view of the transition contract."""
    return tuple(sorted(_ALLOWED.get(status, frozenset())))
