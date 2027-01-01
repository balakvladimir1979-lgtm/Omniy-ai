"""Fail-closed authorization contracts for JARVIS-style OMNIA tool actions.

This module classifies proposed actions and validates owner approvals. It does
not execute tools, create approvals, or persist approval consumption. The
trusted API layer must atomically record consumed approval IDs before dispatch.
Model-authored plans and arguments are always untrusted input.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import re
from typing import Any, Mapping


MAX_ARGUMENTS_CHARS = 16_000
MAX_ACTION_ID_LENGTH = 80
_ACTION_ID = re.compile(r"^[a-z][a-z0-9_.-]{0,79}$")

# Only explicitly registered actions can ever be authorized.
# "owner_approval" means a fresh, action-bound approval is mandatory.
ACTION_POLICIES: dict[str, str] = {
    "web.search": "read_only",
    "memory.search": "read_only",
    "memory.read": "read_only",
    "file.read": "read_only",
    "project.inspect": "read_only",
    "image.analyze": "read_only",
    # OMNIA ECONOMY: discovery and arithmetic are read-only; work/invoicing
    # require action-bound owner approval; money movement/legal acceptance deny.
    "opportunity.search": "read_only",
    "opportunity.evaluate": "read_only",
    "work.prepare": "owner_approval",
    "work.execute": "owner_approval",
    "invoice.prepare": "owner_approval",
    "invoice.issue": "owner_approval",
    "payment.request": "owner_approval",
    "file.prepare": "owner_approval",
    "project.propose_change": "owner_approval",
    "message.send": "owner_approval",
    "device.control": "owner_approval",
    # These actions are deliberately unsupported by this authorization layer.
    "production.deploy": "deny",
    "production.configure": "deny",
    "data.delete": "deny",
    "credentials.read": "deny",
    "contract.accept": "deny",
    "funds.spend": "deny",
    "payout.execute": "deny",
    "financial.trade": "deny",
}


def _canonical_json(value: Any) -> str:
    try:
        encoded = json.dumps(
            value, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        )
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("action_arguments_invalid") from exc
    if len(encoded.encode("utf-8")) > MAX_ARGUMENTS_CHARS:
        raise ValueError("action_arguments_too_large")
    return encoded


def action_fingerprint(action_id: str, arguments: Mapping[str, Any]) -> str:
    """Return a stable digest binding approval to exact action and arguments."""
    if not isinstance(action_id, str) or not _ACTION_ID.fullmatch(action_id):
        raise ValueError("action_id_invalid")
    if not isinstance(arguments, Mapping):
        raise ValueError("action_arguments_invalid")
    payload = {"action_id": action_id, "arguments": dict(arguments)}
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _parse_utc(value: object) -> datetime | None:
    if not isinstance(value, str) or len(value) > 40:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(timezone.utc)


def authorize_action(
    action_id: str,
    arguments: Mapping[str, Any],
    *,
    owner_id: str,
    approval: object = None,
    consumed_approval_ids: set[str] | frozenset[str] = frozenset(),
    now: datetime | None = None,
) -> dict[str, Any]:
    """Return a decision only; never invoke an external or local side effect.

    Approval records must be issued by the trusted owner-facing UI/API, not by
    a model. The caller must atomically consume approval_id before dispatch to
    prevent concurrent replay. Unknown actions and malformed inputs fail closed.
    """
    if not isinstance(owner_id, str) or not owner_id.strip() or len(owner_id) > 160:
        return {"allowed": False, "reason": "owner_identity_invalid", "approval_required": False}
    if not isinstance(action_id, str) or not _ACTION_ID.fullmatch(action_id):
        return {"allowed": False, "reason": "action_id_invalid", "approval_required": False}
    policy = ACTION_POLICIES.get(action_id)
    if policy is None:
        return {"allowed": False, "reason": "action_not_registered", "approval_required": False}
    try:
        fingerprint = action_fingerprint(action_id, arguments)
    except ValueError as exc:
        return {"allowed": False, "reason": str(exc), "approval_required": policy == "owner_approval"}
    if policy == "deny":
        return {
            "allowed": False, "reason": "action_prohibited_by_policy",
            "approval_required": False, "action_fingerprint": fingerprint,
        }
    if policy == "read_only":
        return {
            "allowed": True, "reason": "read_only_action",
            "approval_required": False, "action_fingerprint": fingerprint,
        }

    if not isinstance(approval, dict) or set(approval) != {
        "approval_id", "owner_id", "action_fingerprint", "approved_at", "expires_at"
    }:
        return {
            "allowed": False, "reason": "owner_approval_required",
            "approval_required": True, "action_fingerprint": fingerprint,
        }
    approval_id = approval.get("approval_id")
    if not isinstance(approval_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{12,100}", approval_id):
        reason = "approval_record_invalid"
    elif approval_id in consumed_approval_ids:
        reason = "approval_already_consumed"
    elif approval.get("owner_id") != owner_id:
        reason = "approval_owner_mismatch"
    elif approval.get("action_fingerprint") != fingerprint:
        reason = "approval_action_mismatch"
    else:
        approved_at = _parse_utc(approval.get("approved_at"))
        expires_at = _parse_utc(approval.get("expires_at"))
        current = now or datetime.now(timezone.utc)
        if current.tzinfo is None or current.utcoffset() is None:
            reason = "authorization_clock_invalid"
        elif approved_at is None or expires_at is None or expires_at <= approved_at:
            reason = "approval_time_invalid"
        elif approved_at > current.astimezone(timezone.utc):
            reason = "approval_not_yet_valid"
        elif expires_at <= current.astimezone(timezone.utc):
            reason = "approval_expired"
        else:
            return {
                "allowed": True, "reason": "owner_approval_valid",
                "approval_required": True, "approval_id": approval_id,
                "action_fingerprint": fingerprint,
                "consumption_required": True,
            }
    return {
        "allowed": False, "reason": reason,
        "approval_required": True, "action_fingerprint": fingerprint,
    }
