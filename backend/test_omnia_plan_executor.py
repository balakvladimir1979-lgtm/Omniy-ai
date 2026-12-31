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



def test_plan_runner_executes_steps_in_dependency_order_and_passes_only_dependency_results():
    import asyncio
    from omnia_plan_executor import execute_plan_steps

    plan = valid_payload()
    plan["steps"].append({
        "id": "independent",
        "action": "Независимая ветка",
        "depends_on": [],
        "acceptance_criteria": ["Ветка проверена"],
    })
    calls = []
    async def execute(step, dependencies):
        calls.append((step["id"], dict(dependencies)))
        return {"status": "completed", "reply": "result:" + step["id"]}

    state, outputs = asyncio.run(execute_plan_steps(create_plan_execution(plan), execute))
    assert state["status"] == "completed"
    assert [item[0] for item in calls] == ["collect", "independent", "verify"]
    calls_by_id = dict(calls)
    assert calls_by_id["collect"] == {}
    assert calls_by_id["verify"] == {"collect": {"status": "completed", "reply": "result:collect", "error": ""}}
    assert calls_by_id["independent"] == {}
    assert outputs["verify"]["reply"] == "result:verify"


def test_plan_runner_continues_independent_branch_after_dependency_failure():
    import asyncio
    from omnia_plan_executor import execute_plan_steps

    plan = valid_payload()
    plan["steps"].append({
        "id": "independent",
        "action": "Независимая ветка",
        "depends_on": [],
        "acceptance_criteria": ["Ветка проверена"],
    })
    calls = []
    async def execute(step, dependencies):
        calls.append(step["id"])
        if step["id"] == "collect":
            return {"status": "failed", "error": "upstream unavailable"}
        return {"status": "completed", "reply": "independent done"}

    state, outputs = asyncio.run(execute_plan_steps(create_plan_execution(plan), execute))
    statuses = {step["id"]: step["status"] for step in state["steps"]}
    assert statuses["verify"] == "blocked"
    assert statuses["independent"] == "completed"
    assert set(calls) == {"collect", "independent"}
    assert outputs["collect"]["status"] == "failed"
    assert state["status"] == "failed"



def test_plan_runner_aborts_when_durable_checkpoint_callback_raises():
    import asyncio
    from omnia_plan_executor import execute_plan_steps

    calls = []
    async def execute(step, dependencies):
        calls.append(step["id"])
        raise RuntimeError("checkpoint persistence failed")

    with pytest.raises(RuntimeError, match="checkpoint persistence failed"):
        asyncio.run(execute_plan_steps(create_plan_execution(valid_payload()), execute))
    assert calls == ["collect"]



def test_plan_runner_executes_independent_steps_concurrently_with_bounded_fanout():
    import asyncio
    from omnia_plan_executor import execute_plan_steps

    plan = valid_payload()
    plan["steps"].append({
        "id": "independent",
        "action": "Независимая ветка",
        "depends_on": [],
        "acceptance_criteria": ["Ветка проверена"],
    })
    active = 0
    maximum_active = 0
    both_started = asyncio.Event()
    release = asyncio.Event()

    async def execute(step, dependencies):
        nonlocal active, maximum_active
        active += 1
        maximum_active = max(maximum_active, active)
        if active == 2:
            both_started.set()
        await release.wait()
        active -= 1
        return {"status": "completed", "reply": step["id"]}

    async def scenario():
        runner = asyncio.create_task(
            execute_plan_steps(create_plan_execution(plan), execute, max_concurrency=2)
        )
        await asyncio.wait_for(both_started.wait(), timeout=1)
        release.set()
        return await runner

    state, _ = asyncio.run(scenario())
    assert maximum_active == 2
    assert state["status"] == "completed"


@pytest.mark.parametrize("limit", [0, 5, True, 1.5, "2"])
def test_plan_runner_rejects_invalid_concurrency_limits(limit):
    import asyncio
    from omnia_plan_executor import execute_plan_steps

    async def execute(step, dependencies):
        return {"status": "completed", "reply": "ok"}

    with pytest.raises(ValueError, match="execution_concurrency_invalid"):
        asyncio.run(execute_plan_steps(create_plan_execution(valid_payload()), execute, max_concurrency=limit))



def test_plan_runner_emits_durable_state_snapshots_for_each_transition():
    import asyncio
    from omnia_plan_executor import execute_plan_steps

    snapshots = []

    async def execute(step, dependencies):
        return {"status": "completed", "reply": "verified"}

    async def persist(state):
        snapshots.append(copy.deepcopy(state))

    final_state, _ = asyncio.run(
        execute_plan_steps(
            create_plan_execution(valid_payload()),
            execute,
            on_state_change=persist,
        )
    )
    assert snapshots[0]["steps"][0]["status"] == "ready"
    assert any(
        item["steps"][0]["status"] == "running"
        for item in snapshots
    )
    assert snapshots[-1]["status"] == "completed"
    assert snapshots[-1] == final_state
    assert all(
        item["steps"][0]["status"] != "running"
        for item in snapshots[-1:]
    )



def test_restore_plan_execution_validates_snapshot_and_replays_from_clean_state():
    from omnia_plan_executor import restore_plan_execution

    plan = valid_payload()
    saved = create_plan_execution(plan)
    saved = start_plan_step(saved, "collect")
    saved = finish_plan_step(saved, "collect", outcome="completed", result="old output")
    restored, status = restore_plan_execution(plan, saved)
    assert status == "validated_replay"
    assert restored == create_plan_execution(plan)
    assert restored["steps"][0]["status"] == "ready"
    assert restored["steps"][0]["result"] == ""


@pytest.mark.parametrize("mutation", ["objective", "action", "dependencies", "criteria", "step_order"])
def test_restore_plan_execution_rejects_plan_structure_mismatch(mutation):
    from omnia_plan_executor import restore_plan_execution

    plan = valid_payload()
    saved = create_plan_execution(plan)
    if mutation == "objective":
        saved["objective"] = "different objective"
    elif mutation == "action":
        saved["steps"][0]["action"] = "different action"
    elif mutation == "dependencies":
        saved["steps"][1]["depends_on"] = []
    elif mutation == "criteria":
        saved["steps"][0]["acceptance_criteria"] = ["different criterion"]
    else:
        saved["steps"].reverse()
    restored, status = restore_plan_execution(plan, saved)
    assert status == "rejected_plan_mismatch"
    assert restored == create_plan_execution(plan)


def test_restore_plan_execution_rejects_inconsistent_plan_status():
    from omnia_plan_executor import restore_plan_execution

    plan = valid_payload()
    saved = create_plan_execution(plan)
    saved["status"] = "completed"
    restored, status = restore_plan_execution(plan, saved)
    assert status == "rejected_corrupt_state"
    assert restored == create_plan_execution(plan)


def test_restore_plan_execution_rejects_completed_step_with_pending_dependency():
    from omnia_plan_executor import restore_plan_execution

    plan = valid_payload()
    saved = create_plan_execution(plan)
    saved["steps"][1]["status"] = "completed"
    saved["steps"][1]["result"] = "fabricated completion"
    saved["status"] = "completed"
    restored, status = restore_plan_execution(plan, saved)
    assert status == "rejected_corrupt_state"
    assert restored == create_plan_execution(plan)


def test_restore_plan_execution_rejects_oversized_or_conflicting_step_output():
    from omnia_plan_executor import restore_plan_execution

    plan = valid_payload()
    saved = create_plan_execution(plan)
    saved["steps"][0]["status"] = "completed"
    saved["steps"][0]["result"] = "x" * 6001
    saved["status"] = "in_progress"
    restored, status = restore_plan_execution(plan, saved)
    assert status == "rejected_corrupt_state"
    assert restored == create_plan_execution(plan)


@pytest.mark.parametrize("saved", [[], {"version": 1, "steps": "broken"}, {"version": 1, "steps": [{"id": "x"}]}])
def test_restore_plan_execution_rejects_corrupt_snapshot(saved):
    from omnia_plan_executor import restore_plan_execution

    restored, status = restore_plan_execution(valid_payload(), saved)
    assert status == "rejected_corrupt_state"
    assert restored == create_plan_execution(valid_payload())



def test_plan_runner_cancels_and_awaits_siblings_when_one_step_fails():
    import asyncio
    from omnia_plan_executor import execute_plan_steps

    plan = valid_payload()
    plan["steps"].append({
        "id": "independent",
        "action": "Независимый этап",
        "depends_on": [],
        "acceptance_criteria": ["Этап проверен"],
    })
    both_started = asyncio.Event()
    sibling_cancelled = asyncio.Event()
    started = 0

    async def execute(step, dependencies):
        nonlocal started
        started += 1
        if started == 2:
            both_started.set()
        if step["id"] == "collect":
            await both_started.wait()
            raise RuntimeError("provider failed")
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            sibling_cancelled.set()
            raise

    async def scenario():
        with pytest.raises(RuntimeError, match="provider failed"):
            await execute_plan_steps(create_plan_execution(plan), execute, max_concurrency=2)
        assert sibling_cancelled.is_set()

    asyncio.run(scenario())


def test_plan_runner_bounds_cleanup_when_sibling_suppresses_cancellation():
    import asyncio
    from omnia_plan_executor import execute_plan_steps, PLAN_STEP_CANCEL_TIMEOUT_SECONDS

    plan = valid_payload()
    plan["steps"].append({
        "id": "independent",
        "action": "Независимый этап",
        "depends_on": [],
        "acceptance_criteria": ["Этап проверен"],
    })
    both_started = asyncio.Event()
    cancellation_seen = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()
    started = 0

    async def execute(step, dependencies):
        nonlocal started
        started += 1
        if started == 2:
            both_started.set()
        if step["id"] == "collect":
            await both_started.wait()
            raise RuntimeError("provider failed")
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancellation_seen.set()
            await release.wait()
        finally:
            finished.set()
        return {"status": "completed", "reply": "late result"}

    async def scenario():
        with pytest.raises(RuntimeError, match="provider failed"):
            await asyncio.wait_for(
                execute_plan_steps(create_plan_execution(plan), execute, max_concurrency=2),
                timeout=PLAN_STEP_CANCEL_TIMEOUT_SECONDS + 2,
            )
        assert cancellation_seen.is_set()
        release.set()
        await asyncio.wait_for(finished.wait(), timeout=1)

    asyncio.run(scenario())


def test_plan_runner_cancels_and_awaits_all_steps_when_parent_is_cancelled():
    import asyncio
    from omnia_plan_executor import execute_plan_steps

    plan = valid_payload()
    plan["steps"].append({
        "id": "independent",
        "action": "Независимый этап",
        "depends_on": [],
        "acceptance_criteria": ["Этап проверен"],
    })
    both_started = asyncio.Event()
    cancelled_steps = set()
    started = 0

    async def execute(step, dependencies):
        nonlocal started
        started += 1
        if started == 2:
            both_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled_steps.add(step["id"])
            raise

    async def scenario():
        runner = asyncio.create_task(
            execute_plan_steps(create_plan_execution(plan), execute, max_concurrency=2)
        )
        await asyncio.wait_for(both_started.wait(), timeout=1)
        runner.cancel()
        with pytest.raises(asyncio.CancelledError):
            await runner
        assert cancelled_steps == {"collect", "independent"}

    asyncio.run(scenario())



@pytest.mark.parametrize("empty_result", ["", "   ", "\n\t"])
def test_completed_plan_step_requires_nonempty_evidence(empty_result):
    state = create_plan_execution(valid_payload())
    state = start_plan_step(state, "collect")
    with pytest.raises(ValueError, match="execution_result_invalid"):
        finish_plan_step(state, "collect", outcome="completed", result=empty_result)


def test_plan_runner_rejects_empty_reply_marked_completed():
    import asyncio
    from omnia_plan_executor import execute_plan_steps

    async def execute(step, dependencies):
        return {"status": "completed", "reply": "  "}

    with pytest.raises(ValueError, match="plan_step_executor_result_invalid"):
        asyncio.run(execute_plan_steps(create_plan_execution(valid_payload()), execute))


@pytest.mark.parametrize("bad_field, bad_value, expected_error", [
    ("status", [], "execution_state_step_status_invalid"),
    ("depends_on", [[]], "execution_state_dependency_invalid"),
])
def test_scheduler_rejects_malformed_step_state_types(bad_field, bad_value, expected_error):
    state = create_plan_execution(valid_payload())
    state["steps"][0][bad_field] = bad_value

    with pytest.raises(ValueError, match=expected_error):
        ready_plan_step_ids(state)


def test_scheduler_rejects_malformed_top_level_status():
    state = create_plan_execution(valid_payload())
    state["status"] = []

    with pytest.raises(ValueError, match="execution_state_status_invalid"):
        ready_plan_step_ids(state)


def test_scheduler_rejects_non_text_step_identifier():
    state = create_plan_execution(valid_payload())

    with pytest.raises(ValueError, match="execution_step_unknown"):
        start_plan_step(state, [])


def test_scheduler_rejects_unhashable_step_outcome():
    state = create_plan_execution(valid_payload())
    state = start_plan_step(state, "collect")

    with pytest.raises(ValueError, match="execution_outcome_invalid"):
        finish_plan_step(state, "collect", outcome=[])


def test_plan_runner_rejects_unhashable_executor_status():
    import asyncio
    from omnia_plan_executor import execute_plan_steps

    async def execute(step, dependencies):
        return {"status": [], "reply": "invalid"}

    with pytest.raises(ValueError, match="plan_step_executor_result_invalid"):
        asyncio.run(execute_plan_steps(create_plan_execution(valid_payload()), execute))


@pytest.mark.parametrize(
    "mutate,expected_error",
    [
        (
            lambda state: state.update(status="completed"),
            "execution_state_status_inconsistent",
        ),
        (
            lambda state: state["steps"][1].update(status="ready"),
            "execution_state_dependency_status_invalid",
        ),
        (
            lambda state: state["steps"][0].update(status="completed", result=""),
            "execution_state_step_payload_invalid",
        ),
    ],
)
def test_scheduler_rejects_internally_inconsistent_execution_snapshots(
    mutate, expected_error
):
    state = create_plan_execution(valid_payload())
    mutate(state)

    with pytest.raises(ValueError, match=expected_error):
        ready_plan_step_ids(state)


def test_plan_runner_does_not_report_inconsistent_snapshot_as_completed():
    import asyncio
    from omnia_plan_executor import execute_plan_steps

    state = create_plan_execution(valid_payload())
    state["status"] = "completed"

    async def execute(step, dependencies):
        return {"status": "completed", "reply": "must not execute"}

    with pytest.raises(ValueError, match="execution_state_status_inconsistent"):
        asyncio.run(execute_plan_steps(state, execute))


@pytest.mark.parametrize(
    "mutate,expected_error",
    [
        (
            lambda state: state.update(unexpected="field"),
            "execution_state_schema_invalid",
        ),
        (
            lambda state: state["steps"][0].update(unexpected="field"),
            "execution_state_step_invalid",
        ),
        (
            lambda state: state["steps"][0].update(action=[]),
            "execution_state_step_invalid",
        ),
        (
            lambda state: state["steps"][1].update(depends_on=["verify"]),
            "execution_state_dependency_invalid",
        ),
    ],
)
def test_scheduler_rejects_malformed_execution_state_schema(mutate, expected_error):
    state = create_plan_execution(valid_payload())
    mutate(state)

    with pytest.raises(ValueError, match=expected_error):
        ready_plan_step_ids(state)


def test_scheduler_rejects_dependency_cycles_in_execution_state():
    plan = valid_payload()
    plan["steps"][0]["depends_on"] = ["verify"]
    state = create_plan_execution(valid_payload())
    state["steps"][0]["depends_on"] = ["verify"]

    with pytest.raises(ValueError, match="execution_state_dependency_cycle"):
        ready_plan_step_ids(state)


@pytest.mark.parametrize("failure_reason", ["", "   ", "\n\t"])
def test_failed_plan_step_requires_a_nonblank_failure_reason(failure_reason):
    state = create_plan_execution(valid_payload())
    state = start_plan_step(state, "collect")

    with pytest.raises(ValueError, match="execution_error_invalid"):
        finish_plan_step(
            state, "collect", outcome="failed", error=failure_reason
        )


def test_plan_restore_rejects_failed_step_without_failure_reason():
    from omnia_plan_executor import restore_plan_execution

    saved = create_plan_execution(valid_payload())
    saved["steps"][0]["status"] = "failed"
    saved["steps"][0]["error"] = ""

    restored, status = restore_plan_execution(valid_payload(), saved)

    assert status == "rejected_corrupt_state"
    assert restored["steps"][0]["status"] == "ready"


def test_plan_runner_rejects_failed_executor_result_without_reason():
    import asyncio
    from omnia_plan_executor import execute_plan_steps

    async def execute(step, dependencies):
        return {"status": "failed", "error": "  "}

    with pytest.raises(ValueError, match="execution_error_invalid"):
        asyncio.run(execute_plan_steps(create_plan_execution(valid_payload()), execute))
