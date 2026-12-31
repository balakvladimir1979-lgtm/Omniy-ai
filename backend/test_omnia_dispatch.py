import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from omnia_dispatch import (DedupeConflict, Dispatcher, LaunchRejected, LeaseLost, RunStatus,
                            TaskQueue, normalize_scopes, scopes_overlap, validate_changed_paths, ScopeViolation)


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


class FakeRunner:
    """Idempotent by launch key, like run-automation's dedupeKey."""

    def __init__(self):
        self.runs = {}
        self.statuses = {}
        self.start_error = None
        self.die_after_start = False

    def start(self, launch_key, data):
        if self.start_error:
            raise self.start_error
        handle = self.runs.setdefault(launch_key, f"run-{len(self.runs) + 1}")
        if self.die_after_start:
            self.die_after_start = False
            raise KeyboardInterrupt  # process death: not caught by the dispatcher
        return handle

    def status(self, handle):
        return self.statuses.get(handle, RunStatus("running"))


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def make_queue(tmp_path, clock):
    def make(**kwargs):
        return TaskQueue(str(tmp_path / "queue.db"), clock=clock, **kwargs)
    return make


def add(queue, key, *scopes, **kwargs):
    return queue.enqueue(key, {"goal": key}, list(scopes or [f"topic:{key}"]), **kwargs)


def test_resubmission_is_deduplicated_and_changed_work_is_rejected(make_queue):
    queue = make_queue()
    first = add(queue, "a", "path:backend/main.py")
    assert add(queue, "a", "path:Backend/Main.py") == first
    with pytest.raises(DedupeConflict):
        add(queue, "a", "path:app.js")
    assert [e["event"] for e in queue.journal(first)] == ["enqueued"]


@pytest.mark.parametrize("scope", ["path:../x", "path:/etc", "path:backend/*.py", "path:", "topic: ", "main.py"])
def test_ambiguous_scopes_are_rejected(scope):
    with pytest.raises(ValueError):
        normalize_scopes([scope])


def test_scope_overlap_respects_path_segments():
    assert scopes_overlap(["path:backend"], ["path:backend/main.py"])
    assert not scopes_overlap(["path:back"], ["path:backend/main.py"])
    assert not scopes_overlap(["path:lease"], ["topic:lease"])


def test_oversized_payload_and_empty_scope_are_rejected(make_queue):
    queue = make_queue()
    with pytest.raises(ValueError):
        queue.enqueue("big", {"x": "я" * 4000}, ["topic:big"])
    with pytest.raises(ValueError):
        queue.enqueue("none", {}, [])


def test_parallel_claimers_respect_limit_and_never_share_a_task(make_queue):
    queue = make_queue(max_concurrent=3)
    for number in range(12):
        add(queue, str(number))
    barrier = threading.Barrier(12)

    def claim(number):
        barrier.wait()
        return make_queue(max_concurrent=3).claim_next(f"d{number}")

    with ThreadPoolExecutor(12) as pool:
        claims = [c for c in pool.map(claim, range(12)) if c]
    assert len(claims) == 3
    assert len({c.task_id for c in claims}) == 3


def test_overlapping_task_waits_and_is_not_starved(make_queue):
    queue = make_queue(max_concurrent=5)
    running = add(queue, "running", "path:backend/main.py")
    assert queue.claim_next("d").task_id == running
    add(queue, "broad", "path:backend/main.py", "path:app.js")
    add(queue, "narrow", "path:app.js")
    other = add(queue, "other", "path:docs")
    assert queue.claim_next("d").task_id == other
    assert queue.claim_next("d") is None


def test_next_task_starts_in_the_tick_that_sees_completion(make_queue):
    queue, runner = make_queue(), FakeRunner()
    first, second = add(queue, "a"), add(queue, "b")
    dispatcher = Dispatcher(queue, runner)
    dispatcher.tick()
    assert queue.task(second)["state"] == "queued"
    runner.statuses["run-1"] = RunStatus("succeeded", "PR opened")
    dispatcher.tick()
    assert queue.task(first)["result"] == "PR opened"
    assert queue.task(second)["handle"] == "run-2"


def test_crash_between_launch_and_record_does_not_start_a_second_run(make_queue, clock):
    queue, runner = make_queue(), FakeRunner()
    task = add(queue, "a")
    runner.die_after_start = True
    with pytest.raises(KeyboardInterrupt):
        Dispatcher(queue, runner, owner="dead").tick()
    successor = Dispatcher(make_queue(), runner, owner="new")
    successor.tick()
    assert queue.task(task)["owner"] == "dead"  # lease still live
    clock.now += 121
    successor.tick()
    assert queue.task(task)["owner"] == "new"
    assert queue.task(task)["handle"] == "run-1"
    assert len(runner.runs) == 1


def test_superseded_dispatcher_cannot_write(make_queue, clock):
    queue = make_queue()
    add(queue, "a")
    old = queue.claim_next("old")
    clock.now += 121
    with pytest.raises(LeaseLost):
        queue.record_launch(old, "old", "run-1")
    queue.heartbeat("new")
    with pytest.raises(LeaseLost):
        queue.finish(old, "old", succeeded=True, result="stale")


def test_expired_lease_with_live_run_keeps_scope_locked(make_queue, clock):
    queue, runner = make_queue(max_concurrent=2), FakeRunner()
    add(queue, "a", "path:x")
    Dispatcher(queue, runner).tick()
    waiting = add(queue, "b", "path:x")
    clock.now += 10_000
    Dispatcher(queue, runner).tick()
    assert queue.task(waiting)["state"] == "queued"
    assert len(runner.runs) == 1


def test_unknown_launch_outcome_backs_off_then_blocks_without_releasing(make_queue, clock):
    queue, runner = make_queue(max_launch_errors=2), FakeRunner()
    task, waiting = add(queue, "a"), add(queue, "b")
    runner.start_error = TimeoutError("Bearer secret")
    dispatcher = Dispatcher(queue, runner)
    dispatcher.tick()
    dispatcher.tick()  # inside backoff: no second attempt
    assert queue.task(task)["launch_errors"] == 1
    clock.now += 31
    dispatcher.tick()
    assert queue.task(task)["state"] == "blocked"
    assert queue.task(waiting)["state"] == "queued"
    assert "secret" not in str(queue.journal(task))
    runner.start_error = None
    queue.resolve_blocked(task, outcome="adopt", handle="run-9", note="found in run list")
    runner.statuses["run-9"] = RunStatus("succeeded")
    dispatcher.tick()
    assert queue.task(task)["state"] == "succeeded"
    assert queue.task(waiting)["state"] == "active"


def test_abandoning_a_blocked_task_releases_its_slot(make_queue):
    queue, runner = make_queue(max_launch_errors=1), FakeRunner()
    task = add(queue, "a")
    runner.start_error = TimeoutError()
    Dispatcher(queue, runner).tick()
    queue.resolve_blocked(task, outcome="abandon", note="cancelled by operator")
    assert queue.task(task)["state"] == "failed"


def test_failed_runs_back_off_with_new_keys_until_exhausted(make_queue, clock):
    queue, runner = make_queue(), FakeRunner()
    task = add(queue, "a", max_failures=2)
    dispatcher = Dispatcher(queue, runner)
    dispatcher.tick()
    runner.statuses["run-1"] = RunStatus("failed", "gave up")
    dispatcher.tick()
    dispatcher.tick()
    assert len(runner.runs) == 1
    clock.now += 31
    dispatcher.tick()
    prefix = f"omnia-{queue.queue_id}-task-1-run-"
    assert list(runner.runs) == [prefix + "1", prefix + "2"]
    runner.statuses["run-2"] = RunStatus("failed")
    dispatcher.tick()
    assert queue.task(task)["state"] == "failed"


def test_rejected_launch_reuses_the_key(make_queue, clock):
    queue, runner = make_queue(), FakeRunner()
    task = add(queue, "a")
    runner.start_error = LaunchRejected("limit")
    dispatcher = Dispatcher(queue, runner)
    dispatcher.tick()
    assert queue.task(task)["state"] == "queued"
    runner.start_error = None
    clock.now += 31
    dispatcher.tick()
    assert list(runner.runs) == [f"omnia-{queue.queue_id}-task-1-run-1"]


def test_run_forever_wakes_on_event(make_queue):
    queue, runner = make_queue(), FakeRunner()
    add(queue, "a")
    stop, started = threading.Event(), threading.Event()
    original = runner.start
    runner.start = lambda *args: (started.set(), original(*args))[1]
    dispatcher = Dispatcher(queue, runner)
    thread = threading.Thread(target=dispatcher.run_forever, args=(stop, 30))
    thread.start()
    assert started.wait(5)
    stop.set()
    dispatcher.wake()
    thread.join(5)
    assert not thread.is_alive()


def test_rejection_after_an_unconfirmed_launch_keeps_the_scope(make_queue, clock):
    queue, runner = make_queue(max_concurrent=2), FakeRunner()
    task, waiting = add(queue, "a", "path:x"), add(queue, "b", "path:x")
    runner.die_after_start = True  # the run exists, the handle was never recorded
    with pytest.raises(KeyboardInterrupt):
        Dispatcher(queue, runner).tick()
    clock.now += 121
    runner.start_error = LaunchRejected("task limit")
    Dispatcher(queue, runner).tick()
    assert queue.task(task)["state"] == "active"
    assert queue.task(waiting)["state"] == "queued"


def test_rejected_launches_never_exhaust_the_failure_budget(make_queue, clock):
    queue, runner = make_queue(), FakeRunner()
    task = add(queue, "a", max_failures=2)
    runner.start_error = LaunchRejected("task limit")
    dispatcher = Dispatcher(queue, runner)
    for _ in range(6):
        dispatcher.tick()
        clock.now += 3601
    assert queue.task(task)["state"] == "queued"
    assert queue.task(task)["failures"] == 0
    runner.start_error = None
    dispatcher.tick()
    assert queue.task(task)["state"] == "active"


def test_recreated_queue_does_not_reuse_launch_keys(tmp_path, clock):
    runner = FakeRunner()
    for name in ("old.db", "new.db"):
        queue = TaskQueue(str(tmp_path / name), clock=clock)
        add(queue, name)
        Dispatcher(queue, runner).tick()
    assert len(runner.runs) == 2


def test_launch_budget_stops_new_runs_until_the_window_passes(make_queue, clock):
    queue, runner = make_queue(max_launches=1, budget_window_seconds=1000), FakeRunner()
    add(queue, "a")
    second = add(queue, "b")
    dispatcher = Dispatcher(queue, runner)
    dispatcher.tick()
    runner.statuses["run-1"] = RunStatus("succeeded")
    dispatcher.tick()
    assert queue.task(second)["state"] == "queued"
    clock.now += 1001
    dispatcher.tick()
    assert queue.task(second)["state"] == "active"


def test_rejected_launch_does_not_spend_the_budget(make_queue, clock):
    queue, runner = make_queue(max_launches=1), FakeRunner()
    task = add(queue, "a")
    runner.start_error = LaunchRejected("task limit")
    dispatcher = Dispatcher(queue, runner)
    dispatcher.tick()
    runner.start_error = None
    clock.now += 31
    dispatcher.tick()
    assert queue.task(task)["state"] == "active"


def test_existing_queue_schema_is_migrated_without_losing_tasks(tmp_path, clock):
    path = tmp_path / "queue.db"
    # Schema from the first dispatcher revision (#455), before launch accounting
    # and the meta table were introduced in #456.
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            dedupe_key TEXT NOT NULL UNIQUE,
            payload TEXT NOT NULL,
            scopes TEXT NOT NULL,
            priority INTEGER NOT NULL,
            max_failures INTEGER NOT NULL,
            state TEXT NOT NULL DEFAULT 'queued'
                CHECK (state IN ('queued','active','blocked','succeeded','failed')),
            run_no INTEGER NOT NULL DEFAULT 1,
            failures INTEGER NOT NULL DEFAULT 0,
            launch_errors INTEGER NOT NULL DEFAULT 0,
            not_before REAL NOT NULL DEFAULT 0,
            owner TEXT,
            token INTEGER NOT NULL DEFAULT 0,
            lease_expires REAL,
            handle TEXT,
            result TEXT
        );
        CREATE TABLE journal (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task_id INTEGER NOT NULL REFERENCES tasks(id),
            at REAL NOT NULL,
            event TEXT NOT NULL,
            detail TEXT NOT NULL
        );
        INSERT INTO tasks(dedupe_key,payload,scopes,priority,max_failures)
        VALUES ('before-upgrade','{"goal":"keep me"}','["topic:upgrade"]',0,3);
        INSERT INTO journal(task_id,at,event,detail)
        VALUES (1,1000,'enqueued','{}');
    """)
    conn.close()

    queue = TaskQueue(str(path), clock=clock)
    task = queue.task(1)
    assert task["dedupe_key"] == "before-upgrade"
    assert task["payload"] == '{"goal":"keep me"}'
    assert task["launch_attempts"] == 0
    assert task["rejections"] == 0
    assert [event["event"] for event in queue.journal(1)] == ["enqueued"]

    # The upgraded database is usable by the new dispatcher, not merely readable.
    runner = FakeRunner()
    Dispatcher(queue, runner).tick()
    assert queue.task(1)["state"] == "active"
    assert len(runner.runs) == 1


@pytest.mark.parametrize(
    ("scopes", "changed"),
    [
        (["path:backend"], ["backend/main.py", "backend/agents/router.py"]),
        (["path:backend/main.py"], ["backend/main.py"]),
        (["path:backend"], ["Backend/Main.py"]),
    ],
)
def test_changed_paths_must_be_within_declared_path_scopes(scopes, changed):
    validate_changed_paths(scopes, changed)


@pytest.mark.parametrize(
    ("scopes", "changed"),
    [
        (["path:backend"], ["app.js"]),
        (["path:back"], ["backend/main.py"]),
        (["path:backend/main.py"], ["backend/main.py", "docs/README.md"]),
        (["topic:core"], ["backend/main.py"]),
        (["path:backend"], []),
        (["path:backend"], ["backend/../secrets.env"]),
        (["path:backend"], ["/etc/passwd"]),
        (["path:backend"], ["backend\\\\main.py"]),
    ],
)
def test_changed_paths_outside_or_without_a_safe_path_scope_are_rejected(scopes, changed):
    with pytest.raises(ScopeViolation):
        validate_changed_paths(scopes, changed)
