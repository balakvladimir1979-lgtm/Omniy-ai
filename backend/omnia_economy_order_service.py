"""Transactional boundary for OMNIA ECONOMY order lifecycle.

The persistence adapter owns one database transaction that validates and
consumes the exact owner approval and compare-and-swap persists the new state.
No approval is consumed before structural validation. This module never
executes paid work, accepts contracts, issues invoices or moves money.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol

from omnia_economy_order_lifecycle import OrderState, validate_transition


ApprovalVerifier = Callable[[Any, str, str, str, str, int], bool]
PaymentEvidenceVerifier = Callable[[Any, str, str, str], bool]


class OrderPersistence(Protocol):
    def commit_transition(
        self,
        expected: OrderState,
        updated: OrderState,
        *,
        approval_id: str | None,
        approval_verifier: ApprovalVerifier,
        payment_evidence_id: str | None,
        payment_evidence_verifier: PaymentEvidenceVerifier | None,
    ) -> bool:
        """Atomically verify+consume approval (if required) and CAS-save state.

        Implementations MUST perform approval verification/consumption,
        payment-evidence verification/claim (when required), and owner/order/
        revision compare-and-swap in the same DB transaction. Verifiers receive
        the transaction connection so they cannot silently use another store.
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
    "awaiting_payment", "paid", "cancelled", "payment_disputed",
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
    payment_evidence_id: str | None = None,
    verify_payment_evidence: PaymentEvidenceVerifier | None = None,
) -> TransitionResult:
    """Validate first, then atomically authorize and persist the transition."""
    if not callable(verify_approval) or not callable(
        getattr(persistence, "commit_transition", None)
    ):
        raise OrderServiceError("missing_trusted_adapter")

    needs_approval = next_status in _APPROVAL_REQUIRED
    if needs_approval and not approval_id:
        raise OrderServiceError("owner_approval_invalid_or_unavailable")

    # Reject structurally invalid transitions before persistence. Approval
    # and payment evidence are verified/consumed by the adapter inside its
    # transaction to prevent time-of-check/time-of-use races.
    updated = validate_transition(
        current,
        owner_id=owner_id,
        expected_revision=expected_revision,
        next_status=next_status,
        owner_approval_verified=True,
        payment_settlement_verified=(next_status == "paid"),
    )

    if next_status == "paid":
        if not payment_evidence_id or not callable(verify_payment_evidence):
            raise OrderServiceError("verified_payment_evidence_required")

    committed = persistence.commit_transition(
        current,
        updated,
        approval_id=approval_id,
        approval_verifier=verify_approval,
        payment_evidence_id=payment_evidence_id,
        payment_evidence_verifier=verify_payment_evidence,
    )
    if not committed:
        raise OrderServiceError("approval_or_concurrent_update_rejected")
    return TransitionResult(state=updated, persisted=True)
