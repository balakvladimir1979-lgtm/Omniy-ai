"""Transactional boundary for OMNIA ECONOMY order lifecycle.

The service coordinates a pure transition validator with injected persistence
and approval adapters. It never executes paid work or moves money. Production
adapters must implement compare-and-swap inside a database transaction and
verify an action/argument-bound, single-use owner approval.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

from omnia_economy_order_lifecycle import (
    OrderState,
    OrderTransitionError,
    validate_transition,
)


class OrderPersistence(Protocol):
    def compare_and_swap(self, expected: OrderState, updated: OrderState) -> bool:
        """Atomically persist iff owner, order ID and revision still match."""
        ...


ApprovalVerifier = Callable[[str, str, str, str, int], bool]


@dataclass(frozen=True)
class TransitionResult:
    state: OrderState
    persisted: bool


class OrderServiceError(RuntimeError):
    pass


def transition_order(
    current: OrderState,
    *,
    owner_id: str,
    expected_revision: int,
    next_status: str,
    approval_id: str | None,
    verify_approval: ApprovalVerifier,
    persistence: OrderPersistence,
) -> TransitionResult:
    """Verify approval, validate transition and CAS-persist the new state.

    The verifier receives owner, approval ID, order ID, target status and
    expected revision. It must validate exact action+arguments and atomically
    consume the approval in the same transaction as persistence, or use an
    equivalent transactional outbox/claim protocol. If the adapter cannot
    guarantee single-use consumption and state persistence atomically, it
    must reject the operation.
    """
    if not callable(verify_approval) or not hasattr(persistence, "compare_and_swap"):
        raise OrderServiceError("missing_trusted_adapter")
    needs_approval = next_status in {
        "approved", "in_progress", "work_submitted", "verified",
        "invoice_preparation_pending", "invoice_prepared",
        "awaiting_payment", "paid",
    }
    approved = False
    if needs_approval:
        if not approval_id or not verify_approval(
            owner_id, approval_id, current.order_id, next_status, expected_revision
        ):
            raise OrderServiceError("owner_approval_invalid_or_unavailable")
        approved = True

    try:
        updated = validate_transition(
            current,
            owner_id=owner_id,
            expected_revision=expected_revision,
            next_status=next_status,
            owner_approval_verified=approved,
        )
    except OrderTransitionError:
        raise

    if not persistence.compare_and_swap(current, updated):
        raise OrderServiceError("concurrent_update_or_persistence_rejected")
    return TransitionResult(state=updated, persisted=True)
