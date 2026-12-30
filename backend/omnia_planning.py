"""Bounded, non-executable planning contracts for the OMNIA kernel.

Coordinator output is model-authored untrusted data. This module validates only
its structure; it does not execute actions or establish that a plan is correct.
"""
from __future__ import annotations

import json
import re
from typing import Any

PLAN_MARKER = "OMNIA_PLAN_JSON:"
MAX_PLAN_CHARS = 12_000
MIN_STEPS = 2
MAX_STEPS = 5
MAX_CRITERIA = 10
MAX_RISKS = 8
_ID_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")


class DuplicatePlanKey(ValueError):
    """Raised when a JSON object repeats a key."""


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise DuplicatePlanKey("duplicate_json_key")
        result[key] = value
    return result


def _text(value: object, *, field: str, maximum: int = 500) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field}_must_be_text")
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field}_must_not_be_blank")
    if len(normalized) > maximum:
        raise ValueError(f"{field}_too_long")
    return normalized


def _text_list(value: object, *, field: str, minimum: int, maximum: int) -> list[str]:
    if not isinstance(value, list) or not minimum <= len(value) <= maximum:
        raise ValueError(f"{field}_count_out_of_range")
    result = [_text(item, field=field) for item in value]
    if len(set(result)) != len(result):
        raise ValueError(f"{field}_contains_duplicates")
    return result


def validate_plan_payload(payload: object) -> dict[str, Any]:
    """Validate a bounded plan shape and dependency DAG; never execute it."""
    if not isinstance(payload, dict):
        raise ValueError("plan_must_be_object")
    if set(payload) != {"objective", "steps", "acceptance_criteria", "risks"}:
        raise ValueError("plan_fields_invalid")

    objective = _text(payload["objective"], field="objective")
    criteria = _text_list(
        payload["acceptance_criteria"], field="acceptance_criteria",
        minimum=1, maximum=MAX_CRITERIA,
    )
    risks_value = payload["risks"]
    if not isinstance(risks_value, list) or len(risks_value) > MAX_RISKS:
        raise ValueError("risks_count_out_of_range")
    risks = [_text(item, field="risk") for item in risks_value]
    if len(set(risks)) != len(risks):
        raise ValueError("risks_contains_duplicates")

    raw_steps = payload["steps"]
    if not isinstance(raw_steps, list) or not MIN_STEPS <= len(raw_steps) <= MAX_STEPS:
        raise ValueError("steps_count_out_of_range")

    steps: list[dict[str, Any]] = []
    ids: set[str] = set()
    for index, raw in enumerate(raw_steps):
        if not isinstance(raw, dict) or set(raw) != {
            "id", "action", "depends_on", "acceptance_criteria"
        }:
            raise ValueError(f"step_{index}_fields_invalid")
        step_id = raw["id"]
        if not isinstance(step_id, str) or not _ID_RE.fullmatch(step_id):
            raise ValueError(f"step_{index}_id_invalid")
        if step_id in ids:
            raise ValueError("step_ids_not_unique")
        ids.add(step_id)
        dependencies = raw["depends_on"]
        if not isinstance(dependencies, list) or len(dependencies) > MAX_STEPS:
            raise ValueError(f"step_{step_id}_dependencies_invalid")
        if any(not isinstance(item, str) or not _ID_RE.fullmatch(item) for item in dependencies):
            raise ValueError(f"step_{step_id}_dependencies_invalid")
        if len(set(dependencies)) != len(dependencies) or step_id in dependencies:
            raise ValueError(f"step_{step_id}_dependencies_invalid")
        steps.append({
            "id": step_id,
            "action": _text(raw["action"], field=f"step_{step_id}_action"),
            "depends_on": list(dependencies),
            "acceptance_criteria": _text_list(
                raw["acceptance_criteria"],
                field=f"step_{step_id}_acceptance_criteria",
                minimum=1,
                maximum=5,
            ),
        })

    for step in steps:
        if any(dependency not in ids for dependency in step["depends_on"]):
            raise ValueError(f"step_{step['id']}_dependency_missing")

    # A topological pass rejects dependency cycles before the plan is accepted.
    remaining = {step["id"]: set(step["depends_on"]) for step in steps}
    resolved: set[str] = set()
    while remaining:
        ready = [step_id for step_id, deps in remaining.items() if deps.issubset(resolved)]
        if not ready:
            raise ValueError("step_dependency_cycle")
        for step_id in ready:
            resolved.add(step_id)
            del remaining[step_id]

    return {
        "objective": objective,
        "steps": steps,
        "acceptance_criteria": criteria,
        "risks": risks,
    }


def extract_coordinator_plan(reply: str) -> dict[str, Any]:
    """Extract a single strict JSON plan marker from an untrusted model reply."""
    text = str(reply or "")
    marker_count = text.count(PLAN_MARKER)
    if marker_count == 0:
        return {"status": "missing", "plan": None, "error": "plan_marker_missing"}
    if marker_count != 1:
        return {"status": "invalid", "plan": None, "error": "multiple_plan_markers"}

    raw_source = text.split(PLAN_MARKER, 1)[1]
    if len(raw_source) > MAX_PLAN_CHARS:
        return {"status": "invalid", "plan": None, "error": "plan_payload_size_invalid"}
    raw = raw_source.strip()
    if not raw:
        return {"status": "invalid", "plan": None, "error": "plan_payload_size_invalid"}
    try:
        decoder = json.JSONDecoder(object_pairs_hook=_unique_object)
        payload, end = decoder.raw_decode(raw)
        if raw[end:].strip():
            raise ValueError("trailing_content_after_plan")
        plan = validate_plan_payload(payload)
    except DuplicatePlanKey:
        return {"status": "invalid", "plan": None, "error": "duplicate_json_key"}
    except (json.JSONDecodeError, RecursionError):
        return {"status": "invalid", "plan": None, "error": "malformed_plan_json"}
    except ValueError as exc:
        return {"status": "invalid", "plan": None, "error": str(exc)[:120]}
    return {"status": "valid", "plan": plan, "error": ""}
