"""Bridge verified OMNIA ECONOMY order payments into the append-only ledger.

Call this helper inside the SAME database transaction that persists the
order's awaiting_payment -> paid transition. The caller owns commit/rollback.
This module does not create payment evidence or move money.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping

from omnia_economy_ledger import _append_economic_event


PaymentEvidenceVerifier = Callable[[Any, str, str, str], bool]


def append_verified_order_payment(
    conn: Any,
    *,
    owner_id: str,
    order_id: str,
    payment_evidence_id: str,
    amount: Any,
    currency: str,
    idempotency_key: str,
    verify_payment_evidence: PaymentEvidenceVerifier,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Record cash only after trusted evidence verification in caller tx.

    The verifier receives the same transaction connection. It must validate
    the provider settlement, owner and order binding, and reject already-used
    evidence. The ledger event and order state update must commit or roll back
    together in the caller's transaction.
    """
    if not isinstance(owner_id, str) or not owner_id.strip():
        raise ValueError("economy_payment_owner_invalid")
    if not isinstance(order_id, str) or not order_id.strip():
        raise ValueError("economy_payment_order_invalid")
    if not isinstance(payment_evidence_id, str) or not payment_evidence_id.strip():
        raise ValueError("economy_payment_evidence_required")
    if not callable(verify_payment_evidence):
        raise ValueError("economy_payment_verifier_required")

    verified = verify_payment_evidence(
        conn, owner_id, payment_evidence_id, order_id
    )
    if verified is not True:
        raise ValueError("economy_payment_evidence_rejected")

    if metadata is not None and not isinstance(metadata, Mapping):
        raise ValueError("economy_payment_metadata_invalid")
    event_metadata = dict(metadata or {})
    event_metadata.update({
        "order_id": order_id,
        "payment_evidence_id": payment_evidence_id,
        "evidence_verified": True,
    })
    return _append_economic_event(
        conn,
        owner_id=owner_id,
        event_type="payment_received",
        amount=amount,
        currency=currency,
        idempotency_key=idempotency_key,
        reference=payment_evidence_id,
        metadata=event_metadata,
    )
