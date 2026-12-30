"""Deterministic dependency-aware execution state for validated OMNIA plans.

This module schedules bounded model-authored plan steps. It does not grant tool
permissions or perform external side effects; callers must execute each ready
step through their separately authorized agent interface.
"""
from __future__ import annotations

from copy import deepcopy
import asyncio
from typing import Any

from omnia_planning import validate_plan_payload


_TERMINAL = {"completed", "failed", "blocked"}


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


def _step_map(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    steps = state.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("execution_state_steps_invalid")
    result: dict[str, dict[str, Any]] = {}
    for step in steps:
        if not isinstance(step, dict) or not isinstance(step.get("id"), str):
            raise ValueError("execution_state_step_invalid")
        if step["id"] in result:
            raise ValueError("execution_state_duplicate_step")
        result[step["id"]] = step
    for step in result.values():
        if not isinstance(step.get("depends_on"), list) or any(
            dependency not in result for dependency in step["depends_on"]
        ):
            raise ValueError("execution_state_dependency_invalid")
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


def start_plan_step(state: object, step_id: str) -> dict[str, Any]:
    """Move one dependency-ready step to running; reject out-of-order starts."""
    if not isinstance(state, dict):
        raise ValueError("execution_state_invalid")
    updated = deepcopy(state)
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
    if outcome not in {"completed", "failed"}:
        raise ValueError("execution_outcome_invalid")
    if not isinstance(result, str) or len(result) > 6000:
        raise ValueError("execution_result_invalid")
    if not isinstance(error, str) or len(error) > 1000:
        raise ValueError("execution_error_invalid")
    updated = deepcopy(state)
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
    return [
        step["id"] for step in _step_map(state).values()
        if step.get("status") == "ready"
    ]



async def execute_plan_steps(
    state: object,
    execute_step,
    *,
    on_state_change=None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Execute ready plan steps sequentially, persisting every state transition.

    The callback receives a validated step and only the completed outputs of its
    declared dependencies. It must return a dict with status=completed/failed.
    Model-authored actions are data passed to the callback, never executable code.
    """
    if not isinstance(state, dict):
        raise ValueError("execution_state_invalid")
    current = deepcopy(state)
    outputs: dict[str, dict[str, Any]] = {}
    if on_state_change is not None:
        await on_state_change(deepcopy(current))

    while current.get("status") not in {"completed", "failed", "blocked"}:
        ready = ready_plan_step_ids(current)
        if not ready:
            break
        step_id = ready[0]
        steps = _step_map(current)
        step = deepcopy(steps[step_id])
        dependencies = {
            dependency: outputs[dependency]
            for dependency in step["depends_on"]
            if dependency in outputs
        }
        current = start_plan_step(current, step_id)
        if on_state_change is not None:
            await on_state_change(deepcopy(current))
        # Provider/agent failures must be returned as status=failed by the
        # agent adapter. Exceptions escaping it include durable checkpoint
        # persistence failures and must abort the whole kernel run.
        result = await execute_step(step, dependencies)
        if not isinstance(result, dict) or result.get("status") not in {"completed", "failed"}:
            raise ValueError("plan_step_executor_result_invalid")
        outcome = str(result["status"])
        reply = str(result.get("reply") or "")[:6000]
        error = str(result.get("error") or "")[:1000]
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
