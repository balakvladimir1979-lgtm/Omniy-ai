"""Durable single-host queue and dispatcher for OMNIA engineering tasks.

Not imported by the backend and not copied into its images. Design, limits and
the external processes it needs: docs/TASK_DISPATCHER_RFC.md.

Safety rule: elapsed time never releases a task's scopes or concurrency slot.
Only a terminal runner status, a rejection of the first launch attempt or an operator does,
because an expired lease proves the dispatcher is silent, not that the agent is.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Protocol

logger = logging.getLogger(__name__)

# Railway's run-automation accepts at most 8 KiB of data; leave room for the envelope.
MAX_PAYLOAD_BYTES = 7 * 1024

SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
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
    launch_attempts INTEGER NOT NULL DEFAULT 0,
    rejections INTEGER NOT NULL DEFAULT 0,
    not_before REAL NOT NULL DEFAULT 0,
    owner TEXT,
    token INTEGER NOT NULL DEFAULT 0,
    lease_expires REAL,
    handle TEXT,
    result TEXT
);
CREATE TABLE IF NOT EXISTS journal (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id INTEGER NOT NULL REFERENCES tasks(id),
    at REAL NOT NULL,
    event TEXT NOT NULL,
    detail TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS launches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id INTEGER NOT NULL REFERENCES tasks(id),
    at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class DedupeConflict(ValueError):
    """The same dedupe key was reused for different work."""


class LeaseLost(RuntimeError):
    """Another dispatcher owns the task now; the caller must not write to it."""


class LaunchRejected(Exception):
    """Raised by a runner only when it is certain that no run was created."""


@dataclass(frozen=True)
class RunStatus:
    state: str  # 'running', 'succeeded' or 'failed'
    result: str = ""


class Runner(Protocol):
    def start(self, launch_key: str, data: dict) -> str:
        """Start a run and return its handle.

        MUST be idempotent: the same launch_key returns the same run forever.
        """

    def status(self, handle: str) -> RunStatus:
        """Report the authoritative state of a run."""


@dataclass(frozen=True)
class Claim:
    task_id: int
    token: int
    launch_key: str
    handle: str | None
    data: dict


def normalize_scopes(scopes: list[str]) -> list[str]:
    """Accept 'path:<repo path>' (file or directory) and 'topic:<name>'."""
    if not isinstance(scopes, (list, tuple)) or not scopes:
        raise ValueError("A task must declare at least one scope")
    normalized = set()
    for scope in scopes:
        kind, _, value = str(scope).partition(":")
        value = value.strip().casefold()
        if kind == "path":
            value = value.rstrip("/")
            parts = value.split("/")
            if any(part in ("", ".", "..") for part in parts) or any(c in value for c in "*?[\\"):
                raise ValueError(f"Scope must be a literal repository-relative path: {scope!r}")
        elif kind != "topic" or not value:
            raise ValueError(f"Scope must start with 'path:' or 'topic:': {scope!r}")
        normalized.add(f"{kind}:{value}")
    return sorted(normalized)



class ScopeViolation(ValueError):
    """A proposed code change is not covered by its declared path scopes."""


def validate_changed_paths(scopes: list[str], changed_paths: list[str]) -> None:
    """Fail closed unless every changed repository path is inside a declared path scope.

    Topic scopes coordinate conceptual work but cannot prove which files an agent
    changed. A PR/result adapter must call this against the actual changed-file
    list before accepting a development run as successful.
    """
    path_scopes = [scope[5:] for scope in normalize_scopes(scopes)
                   if scope.startswith("path:")]
    if not path_scopes:
        raise ScopeViolation("At least one path: scope is required to validate a code diff")
    if not isinstance(changed_paths, (list, tuple)) or not changed_paths:
        raise ScopeViolation("A non-empty changed-file list is required")

    folded_scopes = [scope.casefold() for scope in path_scopes]
    for path in changed_paths:
        if (not isinstance(path, str) or not path or path.startswith("/")
                or "\\" in path or "\\x00" in path):
            raise ScopeViolation(f"Invalid repository-relative changed path: {path!r}")
        parts = path.split("/")
        if any(part in ("", ".", "..") for part in parts):
            raise ScopeViolation(f"Invalid repository-relative changed path: {path!r}")
        folded_path = path.casefold()
        if not any(folded_path == scope or folded_path.startswith(scope + "/")
                   for scope in folded_scopes):
            raise ScopeViolation(f"Changed path is outside declared path scopes: {path!r}")


def scopes_overlap(left: list[str], right: list[str]) -> bool:
    for a in left:
        for b in right:
            if a == b:
                return True
            if a.startswith("path:") and b.startswith("path:") and (
                    a.startswith(b + "/") or b.startswith(a + "/")):
                return True
    return False


class TaskQueue:
    """SQLite queue. Every state change is one IMMEDIATE transaction.

    The database must be on a local persistent disk shared by all dispatchers;
    network filesystems do not provide the locking this relies on.
    """

    def __init__(self, path: str, *, max_concurrent: int = 1, lease_seconds: float = 120,
                 backoff_seconds: float = 30, max_backoff_seconds: float = 3600,
                 max_launch_errors: int = 5, max_launches: int = 24,
                 budget_window_seconds: float = 86400, clock: Callable[[], float] = time.time):
        if max_concurrent < 1 or lease_seconds <= 0 or max_launch_errors < 1:
            raise ValueError("Concurrency, lease and launch error limits must be positive")
        if max_launches < 1 or budget_window_seconds <= 0:
            raise ValueError("Launch budget and its window must be positive")
        self.max_launches = max_launches
        self.budget_window_seconds = budget_window_seconds
        self.path = path
        self.max_concurrent = max_concurrent
        self.lease_seconds = lease_seconds
        self.backoff_seconds = backoff_seconds
        self.max_backoff_seconds = max_backoff_seconds
        self.max_launch_errors = max_launch_errors
        self.clock = clock
        conn = sqlite3.connect(path, timeout=30)
        try:
            conn.executescript("PRAGMA journal_mode=WAL;" + SCHEMA)
            # CREATE TABLE IF NOT EXISTS does not add columns to a queue created by
            # an older dispatcher. Migrate it before any query uses the new fields.
            columns = {row[1] for row in conn.execute("PRAGMA table_info(tasks)")}
            with conn:
                if "launch_attempts" not in columns:
                    conn.execute(
                        "ALTER TABLE tasks ADD COLUMN launch_attempts INTEGER NOT NULL DEFAULT 0")
                if "rejections" not in columns:
                    conn.execute(
                        "ALTER TABLE tasks ADD COLUMN rejections INTEGER NOT NULL DEFAULT 0")
                # Task ids restart in a new database; the runner remembers old launch keys.
                conn.execute("INSERT OR IGNORE INTO meta VALUES ('queue_id',?)", (uuid.uuid4().hex,))
            self.queue_id = conn.execute("SELECT value FROM meta WHERE key='queue_id'").fetchone()[0]
        finally:
            conn.close()

    @contextmanager
    def _tx(self):
        conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA synchronous=FULL")
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")
        finally:
            conn.close()

    def _log(self, conn, task_id: int, event: str, **detail) -> None:
        conn.execute("INSERT INTO journal(task_id,at,event,detail) VALUES (?,?,?,?)",
                     (task_id, self.clock(), event, json.dumps(detail, ensure_ascii=False)))

    def _backoff(self, count: int) -> float:
        return min(self.max_backoff_seconds, self.backoff_seconds * 2 ** min(count - 1, 30))

    def enqueue(self, dedupe_key: str, payload: dict, scopes: list[str], *,
                priority: int = 0, max_failures: int = 3) -> int:
        """Add a task, or return the existing id for an identical resubmission."""
        if not dedupe_key or not dedupe_key.strip():
            raise ValueError("A nonblank dedupe key is required")
        if not isinstance(payload, dict) or max_failures < 1:
            raise ValueError("payload must be an object and max_failures positive")
        body = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        if len(body.encode()) > MAX_PAYLOAD_BYTES:
            raise ValueError(f"payload exceeds {MAX_PAYLOAD_BYTES} bytes")
        scope_text = json.dumps(normalize_scopes(scopes))
        with self._tx() as conn:
            row = conn.execute("SELECT id,payload,scopes FROM tasks WHERE dedupe_key=?",
                               (dedupe_key,)).fetchone()
            if row:
                if (row["payload"], row["scopes"]) != (body, scope_text):
                    raise DedupeConflict(f"Dedupe key {dedupe_key!r} already names different work")
                return row["id"]
            task_id = conn.execute(
                "INSERT INTO tasks(dedupe_key,payload,scopes,priority,max_failures) VALUES (?,?,?,?,?)",
                (dedupe_key, body, scope_text, priority, max_failures)).lastrowid
            self._log(conn, task_id, "enqueued")
            return task_id

    def _claim_of(self, row) -> Claim:
        launch_key = f"omnia-{self.queue_id}-task-{row['id']}-run-{row['run_no']}"
        data = {"taskId": row["id"], "run": row["run_no"], "scopes": json.loads(row["scopes"]),
                "task": json.loads(row["payload"])}
        return Claim(row["id"], row["token"], launch_key, row["handle"], data)

    def claim_next(self, owner: str) -> Claim | None:
        """Atomically claim the best queued task that fits the limits and scopes."""
        with self._tx() as conn:
            now = self.clock()
            held = conn.execute("SELECT scopes FROM tasks WHERE state IN ('active','blocked')").fetchall()
            if len(held) >= self.max_concurrent:
                return None
            spent = conn.execute("SELECT COUNT(*) FROM launches WHERE at>?",
                                 (now - self.budget_window_seconds,)).fetchone()[0]
            if spent >= self.max_launches:
                return None
            reserved = [scope for row in held for scope in json.loads(row["scopes"])]
            queued = conn.execute(
                "SELECT * FROM tasks WHERE state='queued' AND not_before<=? ORDER BY priority DESC,id",
                (now,)).fetchall()
            for row in queued:
                scopes = json.loads(row["scopes"])
                if scopes_overlap(scopes, reserved):
                    # Reserve for the waiting task so later narrow tasks cannot starve it.
                    reserved.extend(scopes)
                    continue
                conn.execute(
                    "UPDATE tasks SET state='active',owner=?,token=token+1,lease_expires=?,"
                    "handle=NULL,launch_errors=0,launch_attempts=0 WHERE id=?",
                    (owner, now + self.lease_seconds, row["id"]))
                conn.execute("INSERT INTO launches(task_id,at) VALUES (?,?)", (row["id"], now))
                claimed = conn.execute("SELECT * FROM tasks WHERE id=?", (row["id"],)).fetchone()
                self._log(conn, row["id"], "claimed", owner=owner, run=row["run_no"])
                return self._claim_of(claimed)
        return None

    def heartbeat(self, owner: str) -> list[Claim]:
        """Renew this owner's leases and adopt expired ones with a new fencing token."""
        claims = []
        with self._tx() as conn:
            now = self.clock()
            rows = conn.execute(
                "SELECT * FROM tasks WHERE state='active' AND (owner=? OR lease_expires<=?) "
                "AND not_before<=? ORDER BY id", (owner, now, now)).fetchall()
            for row in rows:
                adopted = row["owner"] != owner or row["lease_expires"] <= now
                conn.execute("UPDATE tasks SET owner=?,token=token+?,lease_expires=? WHERE id=?",
                             (owner, int(adopted), now + self.lease_seconds, row["id"]))
                if adopted:
                    self._log(conn, row["id"], "adopted", owner=owner, previous=row["owner"])
                claims.append(self._claim_of(
                    conn.execute("SELECT * FROM tasks WHERE id=?", (row["id"],)).fetchone()))
            # Keep leases alive for own tasks still waiting out a launch backoff.
            conn.execute("UPDATE tasks SET lease_expires=? WHERE state='active' AND owner=?",
                         (now + self.lease_seconds, owner))
        return claims

    def _owned(self, conn, claim: Claim, owner: str):
        row = conn.execute(
            "SELECT * FROM tasks WHERE id=? AND state='active' AND owner=? AND token=? AND lease_expires>?",
            (claim.task_id, owner, claim.token, self.clock())).fetchone()
        if row is None:
            raise LeaseLost(f"Lease lost for task {claim.task_id}")
        return row

    def begin_launch(self, claim: Claim, owner: str) -> None:
        """Persist the attempt before start(), so a crash cannot hide it."""
        with self._tx() as conn:
            self._owned(conn, claim, owner)
            conn.execute("UPDATE tasks SET launch_attempts=launch_attempts+1 WHERE id=?",
                         (claim.task_id,))

    def record_launch(self, claim: Claim, owner: str, handle: str) -> None:
        with self._tx() as conn:
            self._owned(conn, claim, owner)
            conn.execute("UPDATE tasks SET handle=?,launch_errors=0,rejections=0,not_before=0 WHERE id=?",
                         (handle, claim.task_id))
            self._log(conn, claim.task_id, "launched", handle=handle, launch_key=claim.launch_key)

    def record_launch_error(self, claim: Claim, owner: str, error: str) -> None:
        """The outcome of start() is unknown: keep the slot and retry the same key."""
        with self._tx() as conn:
            self._unknown_launch(conn, self._owned(conn, claim, owner), error)

    def _unknown_launch(self, conn, row, error: str) -> None:
        count = row["launch_errors"] + 1
        state = "blocked" if count >= self.max_launch_errors else "active"
        conn.execute("UPDATE tasks SET state=?,launch_errors=?,not_before=? WHERE id=?",
                     (state, count, self.clock() + self._backoff(count), row["id"]))
        self._log(conn, row["id"], "blocked" if state == "blocked" else "launch_unknown",
                  error=error)

    def record_launch_rejected(self, claim: Claim, owner: str, reason: str) -> None:
        """start() created no run. That says nothing about earlier attempts.

        A rejected first attempt is requeued without using the task's failure
        budget: nothing ran. After an earlier unconfirmed attempt the run may
        exist, so the slot and scopes stay held.
        """
        with self._tx() as conn:
            row = self._owned(conn, claim, owner)
            if row["launch_attempts"] > 1:
                self._unknown_launch(conn, row, "LaunchRejected")
                return
            count = row["rejections"] + 1
            conn.execute(
                "UPDATE tasks SET state='queued',rejections=?,not_before=?,result=?,"
                "owner=NULL,lease_expires=NULL WHERE id=?",
                (count, self.clock() + self._backoff(count), f"launch rejected: {reason}"[:4000],
                 row["id"]))
            conn.execute("DELETE FROM launches WHERE id=(SELECT MAX(id) FROM launches WHERE task_id=?)",
                         (row["id"],))
            self._log(conn, row["id"], "rejected", reason=reason[:4000])

    def _finish(self, conn, row, succeeded: bool, result: str) -> None:
        failures = row["failures"] + (0 if succeeded else 1)
        state = "succeeded" if succeeded else ("failed" if failures >= row["max_failures"] else "queued")
        not_before = self.clock() + self._backoff(failures) if state == "queued" else 0
        conn.execute(
            "UPDATE tasks SET state=?,failures=?,run_no=run_no+?,not_before=?,result=?,"
            "owner=NULL,lease_expires=NULL,handle=NULL WHERE id=?",
            (state, failures, int(state == "queued"), not_before, result, row["id"]))
        self._log(conn, row["id"], "succeeded" if succeeded else "failed",
                  result=result, next_state=state)

    def finish(self, claim: Claim, owner: str, *, succeeded: bool, result: str) -> None:
        with self._tx() as conn:
            self._finish(conn, self._owned(conn, claim, owner), succeeded, result)

    def resolve_blocked(self, task_id: int, *, outcome: str, note: str, handle: str = "") -> None:
        """Operator decision for a blocked task, made after inspecting the runner."""
        if outcome not in ("adopt", "not_started", "abandon") or not note.strip():
            raise ValueError("outcome must be adopt, not_started or abandon, with a note")
        if outcome == "adopt" and not handle:
            raise ValueError("adopt requires the handle of the existing run")
        with self._tx() as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id=? AND state='blocked'", (task_id,)).fetchone()
            if row is None:
                raise ValueError(f"Task {task_id} is not blocked")
            self._log(conn, task_id, "resolved", outcome=outcome, note=note)
            if outcome == "adopt":
                conn.execute("UPDATE tasks SET state='active',handle=?,launch_errors=0,not_before=0,"
                             "lease_expires=0 WHERE id=?", (handle, task_id))
            elif outcome == "not_started":
                conn.execute("UPDATE tasks SET state='queued',owner=NULL,lease_expires=NULL,"
                             "launch_errors=0,not_before=0 WHERE id=?", (task_id,))
            else:
                self._finish(conn, {**dict(row), "max_failures": 1}, False, note)

    def task(self, task_id: int) -> dict:
        with self._tx() as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
            if row is None:
                raise KeyError(task_id)
            return dict(row)

    def journal(self, task_id: int) -> list[dict]:
        with self._tx() as conn:
            return [{"at": row["at"], "event": row["event"], **json.loads(row["detail"])}
                    for row in conn.execute("SELECT * FROM journal WHERE task_id=? ORDER BY id", (task_id,))]


class Dispatcher:
    def __init__(self, queue: TaskQueue, runner: Runner, *, owner: str | None = None):
        self.queue = queue
        self.runner = runner
        self.owner = owner or uuid.uuid4().hex
        self._wake = threading.Event()

    def wake(self) -> None:
        """Hint from an external event. tick() still asks the runner for the truth."""
        self._wake.set()

    def tick(self) -> None:
        """Reconcile active runs, then fill free slots in the same pass."""
        for claim in self.queue.heartbeat(self.owner):
            self._guarded(claim)
        while claim := self.queue.claim_next(self.owner):
            self._guarded(claim)

    def _guarded(self, claim: Claim) -> None:
        try:
            # Earlier runner calls may have been slow: renew, and skip if superseded.
            current = {c.task_id: c for c in self.queue.heartbeat(self.owner)}.get(claim.task_id)
            if current is None or current.token != claim.token:
                return
            if current.handle is None:
                self._launch(current)
            else:
                self._poll(current)
        except LeaseLost:
            logger.warning("Lease lost for task %s; leaving it to the new owner", claim.task_id)

    def _launch(self, claim: Claim) -> None:
        self.queue.begin_launch(claim, self.owner)
        try:
            handle = self.runner.start(claim.launch_key, claim.data)
            if not isinstance(handle, str) or not handle:
                raise ValueError("Runner returned no handle")
        except LaunchRejected as exc:
            self.queue.record_launch_rejected(claim, self.owner, str(exc))
        except Exception as exc:
            # Exception text may carry credentials from the transport; store the type only.
            logger.warning("Launch outcome unknown for task %s (%s)", claim.task_id, type(exc).__name__)
            self.queue.record_launch_error(claim, self.owner, type(exc).__name__)
        else:
            self.queue.record_launch(claim, self.owner, handle)

    def _poll(self, claim: Claim) -> None:
        try:
            status = self.runner.status(claim.handle)
        except Exception as exc:
            logger.warning("Status unavailable for task %s (%s)", claim.task_id, type(exc).__name__)
            return
        if status.state in ("succeeded", "failed"):
            self.queue.finish(claim, self.owner, succeeded=status.state == "succeeded",
                              result=status.result[:4000])

    def run_forever(self, stop: threading.Event, poll_seconds: float = 15) -> None:
        """Needs a supervised long-running process; set stop then wake() to end it."""
        if poll_seconds >= self.queue.lease_seconds / 2:
            raise ValueError("poll_seconds must be less than half the lease")
        while not stop.is_set():
            self._wake.clear()
            try:
                self.tick()
            except Exception:
                logger.exception("Dispatcher tick failed; retrying")
            self._wake.wait(poll_seconds)
