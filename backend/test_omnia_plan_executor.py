import copy

import pytest

from omnia_plan_executor import (
    create_plan_execution,
    finish_plan_step,
    ready_plan_step_ids,
    start_plan_step,
)


def valid_payload():
    return {
        "objective": "Проверить задачу",
        "steps": [
            {"id": "collect", "action": "Собрать данные", "depends_on": [],
             "acceptance_criteria": ["Данные собраны"]},
            {"id": "verify", "action": "Проверить данные", "depends_on": ["collect"],
             "acceptance_criteria": ["Данные проверены"]},
        ],
        "acceptance_criteria": ["Результат обоснован"],
        "risks": [],
    }


def test_plan_scheduler_releases_dependants_only_after_completion():
    state = create_plan_execution(valid_payload())
    assert ready_plan_step_ids(state) == ["collect"]
    with pytest.raises(ValueError, match="execution_step_not_ready"):
        start_plan_step(state, "verify")

    state = start_plan_step(state, "collect")
    assert state["status"] == "in_progress"
    state = finish_plan_step(state, "collect", outcome="completed", result="Исходные данные собраны")
    assert ready_plan_step_ids(state) == ["verify"]
    state = start_plan_step(state, "verify")
    state = finish_plan_step(state, "verify", outcome="completed", result="Проверка завершена")
    assert state["status"] == "completed"


def test_plan_scheduler_allows_independent_steps_to_run_in_parallel():
    plan = valid_payload()
    plan["steps"].append({
        "id": "independent",
        "action": "Независимая проверка",
        "depends_on": [],
        "acceptance_criteria": ["Проверка выполнена"],
    })
    state = create_plan_execution(plan)
    assert ready_plan_step_ids(state) == ["collect", "independent"]


def test_failed_step_blocks_only_its_descendants():
    plan = valid_payload()
    plan["steps"].extend([
        {
            "id": "independent",
            "action": "Независимая ветка",
            "depends_on": [],
            "acceptance_criteria": ["Ветка проверена"],
        },
        {
            "id": "downstream",
            "action": "Зависимый этап",
            "depends_on": ["verify"],
            "acceptance_criteria": ["Этап выполнен"],
        },
    ])
    state = create_plan_execution(plan)
    state = start_plan_step(state, "collect")
    state = finish_plan_step(state, "collect", outcome="failed", error="provider timeout")
    statuses = {step["id"]: step["status"] for step in state["steps"]}
    assert statuses["verify"] == "blocked"
    assert statuses["downstream"] == "blocked"
    assert statuses["independent"] == "ready"
    assert ready_plan_step_ids(state) == ["independent"]
    assert state["status"] == "ready_with_failures"


def test_step_result_is_recorded_only_for_success():
    state = create_plan_execution(valid_payload())
    state = start_plan_step(state, "collect")
    state = finish_plan_step(state, "collect", outcome="completed", result="  done  ")
    step = next(item for item in state["steps"] if item["id"] == "collect")
    assert step["result"] == "done"
    assert step["error"] == ""


@pytest.mark.parametrize("outcome", ["skipped", "running", "blocked", ""])
def test_invalid_step_outcome_is_rejected(outcome):
    state = create_plan_execution(valid_payload())
    state = start_plan_step(state, "collect")
    with pytest.raises(ValueError, match="execution_outcome_invalid"):
        finish_plan_step(state, "collect", outcome=outcome)


def test_execution_transitions_do_not_mutate_previous_snapshot():
    original = create_plan_execution(valid_payload())
    running = start_plan_step(original, "collect")
    assert original["steps"][0]["status"] == "ready"
    assert running["steps"][0]["status"] == "running"
