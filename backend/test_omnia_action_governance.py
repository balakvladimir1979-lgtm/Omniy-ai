import pytest

from datetime import datetime, timezone

from omnia_action_governance import action_fingerprint, authorize_action


NOW = datetime(2027, 1, 1, 12, 0, tzinfo=timezone.utc)
OWNER = "owner-123"


def grant(action_id, arguments, **overrides):
    value = {
        "approval_id": "approval_123456789",
        "owner_id": OWNER,
        "action_fingerprint": action_fingerprint(action_id, arguments),
        "approved_at": "2027-01-01T11:59:00Z",
        "expires_at": "2027-01-01T12:05:00Z",
    }
    value.update(overrides)
    return value


def test_read_only_registered_action_needs_no_approval():
    result = authorize_action(
        "web.search", {"query": "weather"}, owner_id=OWNER, now=NOW
    )
    assert result["allowed"] is True
    assert result["approval_required"] is False


def test_side_effect_action_requires_owner_approval():
    result = authorize_action(
        "message.send", {"recipient": "user", "text": "hello"},
        owner_id=OWNER, now=NOW,
    )
    assert result["allowed"] is False
    assert result["reason"] == "owner_approval_required"


def test_valid_owner_approval_is_bound_to_exact_action_and_arguments():
    args = {"recipient": "user", "text": "hello"}
    result = authorize_action(
        "message.send", args, owner_id=OWNER,
        approval=grant("message.send", args), now=NOW,
    )
    assert result["allowed"] is True
    assert result["consumption_required"] is True
    assert result["approval_id"] == "approval_123456789"


def test_approval_cannot_be_reused_after_consumption():
    args = {"recipient": "user", "text": "hello"}
    approval = grant("message.send", args)
    result = authorize_action(
        "message.send", args, owner_id=OWNER, approval=approval,
        consumed_approval_ids={"approval_123456789"}, now=NOW,
    )
    assert result["allowed"] is False
    assert result["reason"] == "approval_already_consumed"


def test_approval_does_not_authorize_modified_arguments_or_action():
    args = {"recipient": "user", "text": "hello"}
    approval = grant("message.send", args)
    changed = authorize_action(
        "message.send", {"recipient": "attacker", "text": "hello"},
        owner_id=OWNER, approval=approval, now=NOW,
    )
    wrong_action = authorize_action(
        "device.control", args, owner_id=OWNER, approval=approval, now=NOW,
    )
    assert changed["reason"] == "approval_action_mismatch"
    assert wrong_action["reason"] == "approval_action_mismatch"


def test_approval_from_another_owner_is_rejected():
    args = {"recipient": "user", "text": "hello"}
    result = authorize_action(
        "message.send", args, owner_id=OWNER,
        approval=grant("message.send", args, owner_id="someone-else"), now=NOW,
    )
    assert result["reason"] == "approval_owner_mismatch"


def test_expired_and_future_approvals_are_rejected():
    args = {"recipient": "user", "text": "hello"}
    expired = grant("message.send", args, expires_at="2027-01-01T11:59:59Z")
    future = grant("message.send", args, approved_at="2027-01-01T12:00:01Z")
    assert authorize_action(
        "message.send", args, owner_id=OWNER, approval=expired, now=NOW,
    )["reason"] == "approval_expired"
    assert authorize_action(
        "message.send", args, owner_id=OWNER, approval=future, now=NOW,
    )["reason"] == "approval_not_yet_valid"


def test_production_and_destructive_actions_are_denied_even_with_approval():
    args = {"environment": "production"}
    result = authorize_action(
        "production.deploy", args, owner_id=OWNER,
        approval=grant("production.deploy", args), now=NOW,
    )
    assert result["allowed"] is False
    assert result["reason"] == "action_prohibited_by_policy"


def test_unknown_actions_fail_closed():
    result = authorize_action(
        "shell.execute", {"command": "echo unsafe"}, owner_id=OWNER, now=NOW
    )
    assert result["allowed"] is False
    assert result["reason"] == "action_not_registered"


def test_non_json_and_oversized_arguments_fail_closed():
    invalid = authorize_action(
        "file.prepare", {"content": object()}, owner_id=OWNER, now=NOW
    )
    huge = authorize_action(
        "file.prepare", {"content": "x" * 17_000}, owner_id=OWNER, now=NOW
    )
    assert invalid["allowed"] is False
    assert invalid["reason"] == "action_arguments_invalid"
    assert huge["allowed"] is False
    assert huge["reason"] == "action_arguments_too_large"


def test_fingerprint_is_key_order_independent():
    assert action_fingerprint("file.prepare", {"a": 1, "b": 2}) == action_fingerprint(
        "file.prepare", {"b": 2, "a": 1}
    )



@pytest.mark.parametrize("action_id", ["opportunity.search", "opportunity.evaluate"])
def test_economy_discovery_and_evaluation_are_read_only(action_id):
    result = authorize_action(
        action_id, {"query": "legitimate software work"}, owner_id=OWNER, now=NOW
    )
    assert result["allowed"] is True
    assert result["approval_required"] is False


@pytest.mark.parametrize(
    "action_id",
    ["work.prepare", "work.execute", "invoice.prepare", "invoice.issue", "payment.request"],
)
def test_economy_external_commitments_require_exact_owner_approval(action_id):
    args = {"reference": "task-42", "amount": "125.00"}
    pending = authorize_action(action_id, args, owner_id=OWNER, now=NOW)
    approved = authorize_action(
        action_id, args, owner_id=OWNER,
        approval=grant(action_id, args), now=NOW,
    )
    assert pending["allowed"] is False
    assert pending["reason"] == "owner_approval_required"
    assert approved["allowed"] is True
    assert approved["consumption_required"] is True


@pytest.mark.parametrize(
    "action_id",
    ["contract.accept", "funds.spend", "payout.execute", "financial.trade"],
)
def test_economy_legal_and_money_movement_actions_are_denied(action_id):
    args = {"reference": "task-42", "amount": "125.00"}
    result = authorize_action(
        action_id, args, owner_id=OWNER,
        approval=grant(action_id, args), now=NOW,
    )
    assert result["allowed"] is False
    assert result["reason"] == "action_prohibited_by_policy"
