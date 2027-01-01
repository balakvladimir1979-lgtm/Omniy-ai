import unittest

from omnia_economy_order_lifecycle import OrderState
from omnia_economy_order_service import OrderServiceError, transition_order


class MemoryPersistence:
    def __init__(self, commit=True):
        self.commit = commit
        self.calls = []

    def commit_transition(self, expected, updated, *, approval_id, approval_verifier, payment_evidence_id, payment_evidence_verifier):
        self.calls.append((expected, updated, approval_id, payment_evidence_id))
        if payment_evidence_id is not None and (
            payment_evidence_verifier is None or not payment_evidence_verifier(
                None, expected.owner_id, payment_evidence_id, expected.order_id
            )
        ):
            return False
        if approval_id is not None and not approval_verifier(
            None, expected.owner_id, approval_id, expected.order_id,
            updated.status, expected.revision
        ):
            return False
        return self.commit


class OrderServiceTests(unittest.TestCase):
    def test_read_only_evaluation_does_not_need_approval(self):
        store = MemoryPersistence()
        result = transition_order(
            OrderState("o1", "owner", "discovered"),
            owner_id="owner", expected_revision=0,
            next_status="evaluated", approval_id=None,
            verify_approval=lambda *args: False, persistence=store,
        )
        self.assertTrue(result.persisted)
        self.assertEqual(result.state.status, "evaluated")

    def test_sensitive_transition_verifies_exact_bound_approval(self):
        store = MemoryPersistence()
        seen = []
        def verify(*args):
            seen.append(args)
            return True
        result = transition_order(
            OrderState("o1", "owner", "approved", 1),
            owner_id="owner", expected_revision=1,
            next_status="in_progress", approval_id="approval-1",
            verify_approval=verify, persistence=store,
        )
        self.assertEqual(seen, [(None, "owner", "approval-1", "o1", "in_progress", 1)])
        self.assertEqual(result.state.revision, 2)

    def test_missing_or_rejected_approval_fails_closed(self):
        with self.assertRaisesRegex(OrderServiceError, "owner_approval_invalid"):
            transition_order(
                OrderState("o1", "owner", "approved"),
                owner_id="owner", expected_revision=0,
                next_status="in_progress", approval_id=None,
                verify_approval=lambda *args: True, persistence=MemoryPersistence(),
            )
        with self.assertRaisesRegex(OrderServiceError, "approval_or_concurrent"):
            transition_order(
                OrderState("o1", "owner", "approved"),
                owner_id="owner", expected_revision=0,
                next_status="in_progress", approval_id="bad",
                verify_approval=lambda *args: False, persistence=MemoryPersistence(),
            )

    def test_compare_and_swap_conflict_is_rejected(self):
        with self.assertRaisesRegex(OrderServiceError, "approval_or_concurrent"):
            transition_order(
                OrderState("o1", "owner", "discovered"),
                owner_id="owner", expected_revision=0,
                next_status="evaluated", approval_id=None,
                verify_approval=lambda *args: False,
                persistence=MemoryPersistence(commit=False),
            )

    def test_invalid_transition_is_rejected_before_approval_verification(self):
        called = []
        with self.assertRaises(ValueError):
            transition_order(
                OrderState("o1", "owner", "discovered"),
                owner_id="owner", expected_revision=0,
                next_status="paid", approval_id="approval",
                verify_approval=lambda *args: called.append(args) or True,
                persistence=MemoryPersistence(),
            )
        self.assertEqual(called, [])


    def test_paid_requires_verified_external_evidence(self):
        store = MemoryPersistence()
        current = OrderState("o1", "owner", "awaiting_payment", 4)
        with self.assertRaisesRegex(OrderServiceError, "verified_payment_evidence_required"):
            transition_order(
                current, owner_id="owner", expected_revision=4,
                next_status="paid", approval_id="approval",
                verify_approval=lambda *args: True, persistence=store,
            )
        with self.assertRaisesRegex(OrderServiceError, "approval_or_concurrent"):
            transition_order(
                current, owner_id="owner", expected_revision=4,
                next_status="paid", approval_id="approval",
                verify_approval=lambda *args: True, persistence=store,
                payment_evidence_id="receipt-1",
                verify_payment_evidence=lambda *args: False,
            )
        result = transition_order(
            current, owner_id="owner", expected_revision=4,
            next_status="paid", approval_id="approval",
            verify_approval=lambda *args: True, persistence=store,
            payment_evidence_id="receipt-1",
            verify_payment_evidence=lambda conn, owner, evidence, order: (
                conn is None and owner == "owner" and evidence == "receipt-1" and order == "o1"
            ),
        )
        self.assertEqual(result.state.status, "paid")
        self.assertEqual(store.calls[-1][3], "receipt-1")

    def test_adapter_failure_does_not_report_success(self):
        class BrokenStore:
            def commit_transition(self, *args, **kwargs):
                raise RuntimeError("db unavailable")
        with self.assertRaisesRegex(RuntimeError, "db unavailable"):
            transition_order(
                OrderState("o1", "owner", "discovered"),
                owner_id="owner", expected_revision=0,
                next_status="evaluated", approval_id=None,
                verify_approval=lambda *args: False, persistence=BrokenStore(),
            )


if __name__ == "__main__":
    unittest.main()
