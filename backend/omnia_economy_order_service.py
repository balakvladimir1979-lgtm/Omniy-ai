"""Transactional boundary for OMNIA ECONOMY order lifecycle.

The persistence adapter owns one database transaction that validates and
consumes the exact owner approval and compare-and-swap persists the new state.
No approval is consumed before structural validation. This module never
executes paid work, accepts contracts, issues invoices or moves money.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

from omnia_economy_order_lifecycle import OrderState, validate_transition


ApprovalVerifier = Callable[[str, str, str, str, int], bool]


class OrderPersistence(Protocol):
    def commit_transition(
        self,
        expected: OrderState,
        updated: OrderState,
        *,
        approval_id: str | None,
        approval_verifier: ApprovalVerifier,
    ) -> bool:
        """Atomically verify+consume approval (if required) and CAS-save state.

        Implementations MUST perform approval verification/consumption and
        owner/order/revision compare-and-swap in the same DB transaction.
        Return False without consuming approval if the state CAS cannot commit.
        """
        ...


@dataclass(frozen=True)
class TransitionResult:
    state: OrderState
    persisted: bool


class OrderServiceError(RuntimeError):
    pass


_APPROVAL_REQUIRED = {
    "approved", "in_progress", "work_submitted", "verified",
    "invoice_preparation_pending", "invoice_prepared",
    "awaiting_payment", "paid",
}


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
    """Validate first, then atomically authorize and persist the transition."""
    if not callable(verify_approval) or not callable(
        getattr(persistence, "commit_transition", None)
    ):
        raise OrderServiceError("missing_trusted_adapter")

    needs_approval = next_status in _APPROVAL_REQUIRED
    if needs_approval and not approval_id:
        raise OrderServiceError("owner_approval_invalid_or_unavailable")

    # Structural validation precedes approval consumption. The approval flag
    # here only permits validation; the trusted persistence transaction below
    # remains responsible for actually verifying and consuming the approval.
    updated = validate_transition(
        current,
        owner_id=owner_id,
        expected_revision=expected_revision,
        next_status=next_status,
        owner_approval_verified=True,
    )

    committed = persistence.commit_transition(
        current,
        updated,
        approval_id=approval_id,
        approval_verifier=verify_approval,
    )
    if not committed:
        raise OrderServiceError("approval_or_concurrent_update_rejected")
    return TransitionResult(state=updated, persisted=True)
