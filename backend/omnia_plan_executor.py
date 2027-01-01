"""Deterministic dependency-aware execution state for validated OMNIA plans.

This module schedules bounded model-authored plan steps. It does not grant tool
permissions or perform external side effects; callers must execute each ready
step through their separately authorized agent interface.
"""
from __future__ import annotations

import asyncio
import logging
from copy import deepcopy
import re
from typing import Any

from omnia_planning import validate_plan_payload


_TERMINAL = {"completed", "failed", "blocked"}


PLAN_STEP_CANCEL_TIMEOUT_SECONDS = 1.0


def _consume_plan_task_result(task: asyncio.Task) -> None:
    """Retrieve a detached step's eventual exception after bounded cancellation."""
    try:
        task.exception()
    except (asyncio.CancelledError, Exception):
        pass


async def _cancel_plan_tasks_bounded(tasks: list[asyncio.Task]) -> None:
    """Cancel sibling steps together and bound cleanup if one suppresses cancellation."""
    pending = set()
    for task in tasks:
        if task.done():
            _consume_plan_task_result(task)
            continue
        task.cancel()
        task.add_done_callback(_consume_plan_task_result)
        pending.add(task)
    if not pending:
        return
    _done, still_running = await asyncio.wait(
        pending, timeout=PLAN_STEP_CANCEL_TIMEOUT_SECONDS
    )
    if still_running:
        logging.getLogger("omnia.plan_executor").error(
            "%d plan step task(s) did not stop within %.1f seconds after cancellation",
            len(still_running), PLAN_STEP_CANCEL_TIMEOUT_SECONDS,
        )


def create_plan_execution(plan: object) -> dict[str, Any]:
    """Create an execution ledger from a structurally validated plan."""
    validated = validate_plan_payload(plan)
    steps = [
        {
            **step,
            "status": "ready" if not step["depends_on"] else "pending",
            "result": "",
            "error": "",
        }
        for step in validated["steps"]
    ]
    return {
        "version": 1,
        "objective": validated["objective"],
        "acceptance_criteria": list(validated["acceptance_criteria"]),
        "steps": steps,
        "status": "ready",
    }



def restore_plan_execution(plan: object, saved_state: object) -> tuple[dict[str, Any], str]:
    """Validate a durable plan snapshot and conservatively prepare it for replay.

    Completed work is deliberately not trusted from the DAG snapshot alone.
    The caller replays every step through its fingerprint-checked agent
    checkpoint path; valid checkpoints are reused, stale or missing ones run
    again. This preserves dependency ordering without treating persisted model
    output as authoritative.
    """
    fresh = create_plan_execution(plan)
    if saved_state is None:
        return fresh, "no_saved_state"
    if not isinstance(saved_state, dict):
        return fresh, "rejected_corrupt_state"
    try:
        expected = create_plan_execution(plan)
        saved_steps = saved_state.get("steps")
        if (
            isinstance(saved_state.get("version"), bool)
            or not isinstance(saved_state.get("version"), int)
            or not isinstance(saved_state.get("objective"), str)
            or not isinstance(saved_state.get("acceptance_criteria"), list)
            or not isinstance(saved_steps, list)
        ):
            return fresh, "rejected_corrupt_state"
        if (
            saved_state.get("version") != expected["version"]
            or saved_state.get("objective") != expected["objective"]
            or saved_state.get("acceptance_criteria") != expected["acceptance_criteria"]
            or len(saved_steps) != len(expected["steps"])
        ):
            return fresh, "rejected_plan_mismatch"
        structural_fields = ("id", "action", "depends_on", "acceptance_criteria")
        for expected_step, saved_step in zip(expected["steps"], saved_steps):
            if not isinstance(saved_step, dict) or any(field not in saved_step for field in structural_fields):
                return fresh, "rejected_corrupt_state"
            if any(saved_step.get(field) != expected_step.get(field) for field in structural_fields):
                return fresh, "rejected_plan_mismatch"
        allowed_statuses = {"pending", "ready", "running", "completed", "failed", "blocked"}
        allowed_plan_statuses = {
            "ready", "in_progress", "in_progress_with_failures",
            "ready_with_failures", "completed", "failed", "blocked",
        }
        if saved_state.get("status") not in allowed_plan_statuses:
            return fresh, "rejected_corrupt_state"
        for step in saved_steps:
            status = step.get("status")
            result = step.get("result", "")
            error = step.get("error", "")
            if (
                not isinstance(status, str)
                or status not in allowed_statuses
                or not isinstance(result, str)
                or len(result) > 6000
                or not isinstance(error, str)
                or len(error) > 1000
            ):
                return fresh, "rejected_corrupt_state"
            if status == "completed" and (not result.strip() or error):
                return fresh, "rejected_corrupt_state"
            if status == "failed" and not error.strip():
                return fresh, "rejected_corrupt_state"
            if status != "completed" and result:
                return fresh, "rejected_corrupt_state"
            if status != "failed" and error:
                return fresh, "rejected_corrupt_state"
        saved_by_id = {step["id"]: step for step in saved_steps}
        for step in saved_steps:
            if step["status"] in {"running", "completed"} and any(
                saved_by_id[dependency]["status"] != "completed"
                for dependency in step["depends_on"]
            ):
                return fresh, "rejected_corrupt_state"
        normalized = deepcopy(saved_state)
        _refresh_state(normalized)
        if (
            normalized.get("status") != saved_state.get("status")
            or [
                step.get("status") for step in normalized.get("steps", [])
            ] != [step.get("status") for step in saved_steps]
        ):
            return fresh, "rejected_corrupt_state"
    except (TypeError, ValueError, KeyError):
        return fresh, "rejected_corrupt_state"
    return fresh, "validated_replay"


def _step_map(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    allowed_plan_statuses = {
        "ready", "in_progress", "in_progress_with_failures",
        "ready_with_failures", "completed", "failed", "blocked",
    }
    if not isinstance(state, dict) or set(state) != {
        "version", "objective", "acceptance_criteria", "steps", "status"
    }:
        raise ValueError("execution_state_schema_invalid")
    if (
        isinstance(state.get("version"), bool)
        or not isinstance(state.get("version"), int)
        or state.get("version") != 1
        or not isinstance(state.get("objective"), str)
        or not state["objective"].strip()
        or len(state["objective"]) > 500
    ):
        raise ValueError("execution_state_metadata_invalid")
    criteria = state.get("acceptance_criteria")
    if (
        not isinstance(criteria, list)
        or not 1 <= len(criteria) <= 10
        or any(not isinstance(item, str) or not item.strip() or len(item) > 500 for item in criteria)
        or len(set(criteria)) != len(criteria)
    ):
        raise ValueError("execution_state_criteria_invalid")
    if not isinstance(state.get("status"), str) or state.get("status") not in allowed_plan_statuses:
        raise ValueError("execution_state_status_invalid")
    steps = state.get("steps")
    if not isinstance(steps, list) or not 2 <= len(steps) <= 5:
        raise ValueError("execution_state_steps_invalid")
    result: dict[str, dict[str, Any]] = {}
    expected_step_fields = {
        "id", "action", "depends_on", "acceptance_criteria",
        "status", "result", "error",
    }
    for step in steps:
        if (
            not isinstance(step, dict)
            or set(step) != expected_step_fields
            or not isinstance(step.get("id"), str)
            or not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", step["id"])
            or not isinstance(step.get("action"), str)
            or not step["action"].strip()
            or len(step["action"]) > 500
        ):
            raise ValueError("execution_state_step_invalid")
        if step["id"] in result:
            raise ValueError("execution_state_duplicate_step")
        status = step.get("status")
        if not isinstance(status, str) or status not in {
            "pending", "ready", "running", "completed", "failed", "blocked"
        }:
            raise ValueError("execution_state_step_status_invalid")
        step_criteria = step.get("acceptance_criteria")
        if (
            not isinstance(step_criteria, list)
            or not 1 <= len(step_criteria) <= 5
            or any(
                not isinstance(item, str) or not item.strip() or len(item) > 500
                for item in step_criteria
            )
            or len(set(step_criteria)) != len(step_criteria)
        ):
            raise ValueError("execution_state_step_criteria_invalid")
        dependencies = step.get("depends_on")
        if (
            not isinstance(dependencies, list)
            or len(dependencies) > 5
            or any(
                not isinstance(dependency, str)
                or not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", dependency)
                for dependency in dependencies
            )
            or len(set(dependencies)) != len(dependencies)
            or step["id"] in dependencies
        ):
            raise ValueError("execution_state_dependency_invalid")
        result[step["id"]] = step
    for step in result.values():
        if any(dependency not in result for dependency in step["depends_on"]):
            raise ValueError("execution_state_dependency_invalid")

    remaining = {
        step_id: set(step["depends_on"]) for step_id, step in result.items()
    }
    resolved: set[str] = set()
    while remaining:
        ready = [
            step_id for step_id, dependencies in remaining.items()
            if dependencies.issubset(resolved)
        ]
        if not ready:
            raise ValueError("execution_state_dependency_cycle")
        for step_id in ready:
            resolved.add(step_id)
            del remaining[step_id]
    return result


def _refresh_state(state: dict[str, Any]) -> None:
    steps = _step_map(state)
    failed_ids = {step_id for step_id, step in steps.items() if step.get("status") == "failed"}
    blocked_ids = {step_id for step_id, step in steps.items() if step.get("status") == "blocked"}

    # Propagate failure only to descendants. Independent branches remain runnable.
    changed = True
    while changed:
        changed = False
        unavailable = failed_ids | blocked_ids
        for step_id, step in steps.items():
            if step.get("status") in {"pending", "ready"} and any(
                dependency in unavailable for dependency in step["depends_on"]
            ):
                step["status"] = "blocked"
                blocked_ids.add(step_id)
                changed = True

    for step in steps.values():
        if step.get("status") == "pending" and all(
            steps[dependency].get("status") == "completed"
            for dependency in step["depends_on"]
        ):
            step["status"] = "ready"

    statuses = [step.get("status") for step in steps.values()]
    if all(status == "completed" for status in statuses):
        state["status"] = "completed"
    elif any(status in {"ready", "running"} for status in statuses):
        state["status"] = "in_progress" if any(status == "running" for status in statuses) else "ready"
        if failed_ids or blocked_ids:
            state["status"] = "in_progress_with_failures" if state["status"] == "in_progress" else "ready_with_failures"
    elif failed_ids or blocked_ids:
        state["status"] = "failed"
    else:
        state["status"] = "blocked"


def _assert_state_consistent(state: dict[str, Any]) -> None:
    """Reject snapshots whose step statuses contradict their dependency graph."""
    steps = _step_map(state)
    for step in steps.values():
        status = step["status"]
        result = step.get("result", "")
        error = step.get("error", "")
        if (
            not isinstance(result, str)
            or len(result) > 6000
            or not isinstance(error, str)
            or len(error) > 1000
            or (status == "completed" and (not result.strip() or error))
            or (status != "completed" and result)
            or (status == "failed" and not error.strip())
            or (status != "failed" and error)
        ):
            raise ValueError("execution_state_step_payload_invalid")
        dependency_statuses = [steps[item]["status"] for item in step["depends_on"]]
        if status in {"ready", "running", "completed"} and any(
            dependency_status != "completed" for dependency_status in dependency_statuses
        ):
            raise ValueError("execution_state_dependency_status_invalid")
        if status == "pending" and all(
            dependency_status == "completed" for dependency_status in dependency_statuses
        ):
            raise ValueError("execution_state_pending_step_has_completed_dependencies")
        if status == "blocked" and not any(
            dependency_status in {"failed", "blocked"} for dependency_status in dependency_statuses
        ):
            raise ValueError("execution_state_blocked_step_has_no_failed_dependency")

    normalized = deepcopy(state)
    _refresh_state(normalized)
    if (
        normalized.get("status") != state.get("status")
        or [step.get("status") for step in normalized.get("steps", [])]
        != [step.get("status") for step in state.get("steps", [])]
    ):
        raise ValueError("execution_state_status_inconsistent")


def start_plan_step(state: object, step_id: str) -> dict[str, Any]:
    """Move one dependency-ready step to running; reject out-of-order starts."""
    if not isinstance(state, dict):
        raise ValueError("execution_state_invalid")
    if not isinstance(step_id, str):
        raise ValueError("execution_step_unknown")
    updated = deepcopy(state)
    _assert_state_consistent(updated)
    steps = _step_map(updated)
    step = steps.get(step_id)
    if step is None:
        raise ValueError("execution_step_unknown")
    if step.get("status") != "ready":
        raise ValueError("execution_step_not_ready")
    if any(steps[dependency].get("status") != "completed" for dependency in step["depends_on"]):
        raise ValueError("execution_step_dependencies_incomplete")
    step["status"] = "running"
    _refresh_state(updated)
    return updated


def finish_plan_step(
    state: object, step_id: str, *, outcome: str, result: str = "", error: str = ""
) -> dict[str, Any]:
    """Finish a running step and release dependants or block failed descendants."""
    if not isinstance(state, dict):
        raise ValueError("execution_state_invalid")
    if not isinstance(step_id, str):
        raise ValueError("execution_step_unknown")
    if not isinstance(outcome, str) or outcome not in {"completed", "failed"}:
        raise ValueError("execution_outcome_invalid")
    if not isinstance(result, str) or len(result) > 6000:
        raise ValueError("execution_result_invalid")
    if outcome == "completed" and not result.strip():
        raise ValueError("execution_result_invalid")
    if (
        not isinstance(error, str)
        or len(error) > 1000
        or (outcome == "failed" and not error.strip())
    ):
        raise ValueError("execution_error_invalid")
    updated = deepcopy(state)
    _assert_state_consistent(updated)
    steps = _step_map(updated)
    step = steps.get(step_id)
    if step is None:
        raise ValueError("execution_step_unknown")
    if step.get("status") != "running":
        raise ValueError("execution_step_not_running")
    step["status"] = outcome
    step["result"] = result.strip() if outcome == "completed" else ""
    step["error"] = error.strip() if outcome == "failed" else ""
    _refresh_state(updated)
    return updated


def ready_plan_step_ids(state: object) -> list[str]:
    """Return currently runnable steps in their original plan order."""
    if not isinstance(state, dict):
        raise ValueError("execution_state_invalid")
    _assert_state_consistent(state)
    return [
        step["id"] for step in _step_map(state).values()
        if step.get("status") == "ready"
    ]



async def execute_plan_steps(
    state: object,
    execute_step,
    *,
    on_state_change=None,
    max_concurrency: int = 2,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Execute dependency-ready DAG layers concurrently with bounded fan-out.

    Each callback receives only completed outputs of declared dependencies.
    State transitions are emitted serially; callback/agent exceptions cancel
    sibling work and propagate so durable persistence failures fail closed.
    Model-authored actions remain data and are never executed as code.
    """
    import asyncio

    if not isinstance(state, dict):
        raise ValueError("execution_state_invalid")
    if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int) or not 1 <= max_concurrency <= 4:
        raise ValueError("execution_concurrency_invalid")
    current = deepcopy(state)
    _assert_state_consistent(current)
    outputs: dict[str, dict[str, Any]] = {}
    if on_state_change is not None:
        await on_state_change(deepcopy(current))

    while current.get("status") not in {"completed", "failed", "blocked"}:
        ready = ready_plan_step_ids(current)
        if not ready:
            break
        batch = ready[:max_concurrency]
        steps = _step_map(current)
        batch_inputs = []
        for step_id in batch:
            step = deepcopy(steps[step_id])
            dependencies = {
                dependency: deepcopy(outputs[dependency])
                for dependency in step["depends_on"]
                if dependency in outputs and outputs[dependency].get("status") == "completed"
            }
            current = start_plan_step(current, step_id)
            batch_inputs.append((step_id, step, dependencies))
            if on_state_change is not None:
                await on_state_change(deepcopy(current))

        async def run_one(step, dependencies):
            result = await execute_step(step, dependencies)
            if (
                not isinstance(result, dict)
                or not isinstance(result.get("status"), str)
                or result.get("status") not in {"completed", "failed"}
            ):
                raise ValueError("plan_step_executor_result_invalid")
            outcome = result["status"]
            reply = result.get("reply") or ""
            error = result.get("error") or ""
            if not isinstance(reply, str) or not isinstance(error, str):
                raise ValueError("plan_step_executor_result_invalid")
            if outcome == "completed" and not reply.strip():
                raise ValueError("plan_step_executor_result_invalid")
            return outcome, reply[:6000], error[:1000]

        tasks = [
            asyncio.create_task(run_one(step, dependencies))
            for _, step, dependencies in batch_inputs
        ]
        try:
            results = await asyncio.gather(*tasks)
        except BaseException:
            # Cancel every sibling at once, but never let a cancellation-resistant
            # provider/task hold the entire plan scheduler indefinitely.
            await _cancel_plan_tasks_bounded(tasks)
            raise

        for (step_id, _step, _dependencies), (outcome, reply, error) in zip(batch_inputs, results):
            current = finish_plan_step(
                current, step_id, outcome=outcome,
                result=reply if outcome == "completed" else "",
                error=error if outcome == "failed" else "",
            )
            outputs[step_id] = {
                "status": outcome,
                "reply": reply if outcome == "completed" else "",
                "error": error if outcome == "failed" else "",
            }
            if on_state_change is not None:
                await on_state_change(deepcopy(current))

    return current, outputs
