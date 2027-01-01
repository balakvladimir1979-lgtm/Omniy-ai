import unittest

from omnia_economy_order_lifecycle import OrderState
from omnia_economy_order_service import (
    OrderServiceError,
    transition_order,
)


class MemoryPersistence:
    def __init__(self):
        self.saved = []

    def compare_and_swap(self, expected, updated):
        self.saved.append((expected, updated))
        return True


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

    def test_execution_requires_exact_approval_adapter(self):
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
        self.assertEqual(seen, [("owner", "approval-1", "o1", "in_progress", 1)])
        self.assertEqual(result.state.revision, 2)

    def test_missing_or_rejected_approval_fails_closed(self):
        with self.assertRaisesRegex(OrderServiceError, "owner_approval_invalid"):
            transition_order(
                OrderState("o1", "owner", "approved"),
                owner_id="owner", expected_revision=0,
                next_status="in_progress", approval_id=None,
                verify_approval=lambda *args: True,
                persistence=MemoryPersistence(),
            )

    def test_compare_and_swap_conflict_is_rejected(self):
        class ConflictStore:
            def compare_and_swap(self, expected, updated):
                return False
        with self.assertRaisesRegex(OrderServiceError, "concurrent_update"):
            transition_order(
                OrderState("o1", "owner", "discovered"),
                owner_id="owner", expected_revision=0,
                next_status="evaluated", approval_id=None,
                verify_approval=lambda *args: False,
                persistence=ConflictStore(),
            )

    def test_adapter_failure_does_not_report_success(self):
        class BrokenStore:
            def compare_and_swap(self, expected, updated):
                raise RuntimeError("db unavailable")
        with self.assertRaises(RuntimeError):
            transition_order(
                OrderState("o1", "owner", "discovered"),
                owner_id="owner", expected_revision=0,
                next_status="evaluated", approval_id=None,
                verify_approval=lambda *args: False,
                persistence=BrokenStore(),
            )


if __name__ == "__main__":
    unittest.main()
