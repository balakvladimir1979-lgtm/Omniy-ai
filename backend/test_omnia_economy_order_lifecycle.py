import unittest

from omnia_economy_order_lifecycle import (
    OrderState,
    OrderTransitionError,
    allowed_next_statuses,
    validate_transition,
)


class OrderLifecycleTests(unittest.TestCase):
    def test_discovery_can_be_evaluated_without_side_effect_approval(self):
        state = validate_transition(
            OrderState("o1", "owner", "discovered"),
            owner_id="owner",
            expected_revision=0,
            next_status="evaluated",
        )
        self.assertEqual((state.status, state.revision), ("evaluated", 1))

    def test_work_requires_owner_approval(self):
        current = OrderState("o1", "owner", "approved", 2)
        with self.assertRaisesRegex(OrderTransitionError, "owner_approval_required"):
            validate_transition(
                current, owner_id="owner", expected_revision=2,
                next_status="in_progress",
            )

    def test_verified_approval_allows_only_the_proposed_transition(self):
        state = validate_transition(
            OrderState("o1", "owner", "approved", 2),
            owner_id="owner",
            expected_revision=2,
            next_status="in_progress",
            owner_approval_verified=True,
        )
        self.assertEqual(state.revision, 3)

    def test_wrong_owner_and_stale_revision_fail_closed(self):
        current = OrderState("o1", "owner", "discovered", 4)
        with self.assertRaisesRegex(OrderTransitionError, "owner_scope_mismatch"):
            validate_transition(
                current, owner_id="other", expected_revision=4,
                next_status="evaluated",
            )
        with self.assertRaisesRegex(OrderTransitionError, "stale_order_revision"):
            validate_transition(
                current, owner_id="owner", expected_revision=3,
                next_status="evaluated",
            )

    def test_no_direct_payment_or_contract_acceptance_transition(self):
        self.assertEqual(allowed_next_statuses("discovered"), ("evaluated", "rejected"))
        with self.assertRaisesRegex(OrderTransitionError, "transition_not_allowed"):
            validate_transition(
                OrderState("o1", "owner", "discovered"),
                owner_id="owner", expected_revision=0, next_status="paid",
                owner_approval_verified=True,
            )


    def test_payment_requires_independent_settlement_evidence(self):
        current = OrderState("o1", "owner", "awaiting_payment", 7)
        with self.assertRaisesRegex(OrderTransitionError, "verified_payment_evidence_required"):
            validate_transition(
                current, owner_id="owner", expected_revision=7,
                next_status="paid", owner_approval_verified=True,
            )
        paid = validate_transition(
            current, owner_id="owner", expected_revision=7,
            next_status="paid", owner_approval_verified=True,
            payment_settlement_verified=True,
        )
        self.assertEqual((paid.status, paid.revision), ("paid", 8))


    def test_cancellation_and_payment_disputes_require_owner_approval(self):
        cases = [
            (OrderState("o1", "owner", "approved", 1), "cancelled"),
            (OrderState("o1", "owner", "in_progress", 1), "cancelled"),
            (OrderState("o1", "owner", "revision_required", 1), "cancelled"),
            (OrderState("o1", "owner", "awaiting_payment", 1), "payment_disputed"),
            (OrderState("o1", "owner", "payment_disputed", 1), "awaiting_payment"),
        ]
        for current, target in cases:
            with self.assertRaisesRegex(OrderTransitionError, "owner_approval_required"):
                validate_transition(
                    current, owner_id="owner", expected_revision=1,
                    next_status=target,
                )
            updated = validate_transition(
                current, owner_id="owner", expected_revision=1,
                next_status=target, owner_approval_verified=True,
            )
            self.assertEqual(updated.status, target)

    def test_terminal_states_cannot_be_reopened(self):
        with self.assertRaisesRegex(OrderTransitionError, "transition_not_allowed"):
            validate_transition(
                OrderState("o1", "owner", "paid"),
                owner_id="owner", expected_revision=0, next_status="awaiting_payment",
                owner_approval_verified=True,
            )


if __name__ == "__main__":
    unittest.main()
