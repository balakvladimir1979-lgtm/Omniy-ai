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



PLAN_AUDIT_MARKER = "OMNIA_PLAN_AUDIT_JSON:"
MAX_PLAN_AUDIT_CHARS = 12_000


def extract_plan_acceptance_audit(reply: str, plan: object) -> dict[str, Any]:
    """Require an exact criterion-by-criterion audit for every validated plan step.

    This validates audit coverage and evidence fields, not the truth of the
    auditor's claims. The audit remains a model assessment and must be reported
    as such.
    """
    try:
        validated = validate_plan_payload(plan)
    except (TypeError, ValueError, RecursionError):
        return {
            "status": "invalid_plan",
            "requires_attention": True,
            "error": "source_plan_invalid",
            "steps": [],
        }

    text = str(reply or "")
    marker_count = text.count(PLAN_AUDIT_MARKER)
    if marker_count == 0:
        return {
            "status": "not_provided",
            "requires_attention": True,
            "error": "plan_audit_marker_missing",
            "steps": [],
        }
    if marker_count != 1:
        return {
            "status": "invalid",
            "requires_attention": True,
            "error": "multiple_plan_audit_markers",
            "steps": [],
        }

    raw = text.split(PLAN_AUDIT_MARKER, 1)[1].strip()
    if not raw or len(raw) > MAX_PLAN_AUDIT_CHARS:
        return {
            "status": "invalid",
            "requires_attention": True,
            "error": "plan_audit_payload_size_invalid",
            "steps": [],
        }
    try:
        decoder = json.JSONDecoder(object_pairs_hook=_unique_object)
        payload, end = decoder.raw_decode(raw)
        if raw[end:].strip():
            raise ValueError("trailing_content_after_plan_audit")
    except DuplicatePlanKey:
        return {
            "status": "invalid",
            "requires_attention": True,
            "error": "duplicate_json_key",
            "steps": [],
        }
    except (json.JSONDecodeError, RecursionError):
        return {
            "status": "invalid",
            "requires_attention": True,
            "error": "malformed_plan_audit_json",
            "steps": [],
        }
    except ValueError as exc:
        return {
            "status": "invalid",
            "requires_attention": True,
            "error": str(exc)[:120],
            "steps": [],
        }

    if not isinstance(payload, dict) or set(payload) != {"steps", "criteria"}:
        return {
            "status": "invalid",
            "requires_attention": True,
            "error": "plan_audit_fields_invalid",
            "steps": [],
        }
    raw_steps = payload["steps"]
    expected_steps = validated["steps"]
    if not isinstance(raw_steps, list) or len(raw_steps) != len(expected_steps):
        return {
            "status": "invalid",
            "requires_attention": True,
            "error": "plan_audit_step_coverage_incomplete",
            "steps": [],
        }

    normalized_steps: list[dict[str, Any]] = []
    all_satisfied = True
    raw_plan_criteria = payload["criteria"]
    expected_plan_criteria = validated["acceptance_criteria"]
    if not isinstance(raw_plan_criteria, list) or len(raw_plan_criteria) != len(expected_plan_criteria):
        return {
            "status": "invalid",
            "requires_attention": True,
            "error": "plan_audit_global_criteria_coverage_incomplete",
            "steps": [],
            "criteria": [],
        }
    normalized_plan_criteria: list[dict[str, str]] = []
    for expected_criterion, raw_criterion in zip(expected_plan_criteria, raw_plan_criteria):
        if not isinstance(raw_criterion, dict) or set(raw_criterion) != {
            "criterion", "status", "evidence"
        }:
            return {
                "status": "invalid",
                "requires_attention": True,
                "error": "plan_audit_global_criterion_fields_invalid",
                "steps": normalized_steps,
                "criteria": normalized_plan_criteria,
            }
        try:
            criterion = _text(raw_criterion["criterion"], field="audited_global_criterion", maximum=500)
            evidence = _text(raw_criterion["evidence"], field="audit_global_evidence", maximum=1000)
        except ValueError as exc:
            return {
                "status": "invalid",
                "requires_attention": True,
                "error": str(exc)[:120],
                "steps": normalized_steps,
                "criteria": normalized_plan_criteria,
            }
        status = raw_criterion["status"]
        if criterion != expected_criterion or not isinstance(status, str) or status not in ("satisfied", "not_satisfied", "uncertain"):
            return {
                "status": "invalid",
                "requires_attention": True,
                "error": "plan_audit_global_criterion_mismatch",
                "steps": normalized_steps,
                "criteria": normalized_plan_criteria,
            }
        if status != "satisfied":
            all_satisfied = False
        normalized_plan_criteria.append({
            "criterion": criterion, "status": status, "evidence": evidence,
        })
    for expected, raw_step in zip(expected_steps, raw_steps):
        if not isinstance(raw_step, dict) or set(raw_step) != {"id", "criteria"}:
            return {
                "status": "invalid",
                "requires_attention": True,
                "error": "plan_audit_step_fields_invalid",
                "steps": normalized_steps,
            }
        if raw_step["id"] != expected["id"]:
            return {
                "status": "invalid",
                "requires_attention": True,
                "error": "plan_audit_step_id_mismatch",
                "steps": normalized_steps,
            }
        raw_criteria = raw_step["criteria"]
        expected_criteria = expected["acceptance_criteria"]
        if not isinstance(raw_criteria, list) or len(raw_criteria) != len(expected_criteria):
            return {
                "status": "invalid",
                "requires_attention": True,
                "error": "plan_audit_criteria_coverage_incomplete",
                "steps": normalized_steps,
            }
        criteria_results: list[dict[str, str]] = []
        for expected_criterion, raw_criterion in zip(expected_criteria, raw_criteria):
            if not isinstance(raw_criterion, dict) or set(raw_criterion) != {
                "criterion", "status", "evidence"
            }:
                return {
                    "status": "invalid",
                    "requires_attention": True,
                    "error": "plan_audit_criterion_fields_invalid",
                    "steps": normalized_steps,
                }
            try:
                criterion = _text(
                    raw_criterion["criterion"], field="audited_criterion", maximum=500
                )
                evidence = _text(
                    raw_criterion["evidence"], field="audit_evidence", maximum=1000
                )
            except ValueError as exc:
                return {
                    "status": "invalid",
                    "requires_attention": True,
                    "error": str(exc)[:120],
                    "steps": normalized_steps,
                }
            status = raw_criterion["status"]
            if criterion != expected_criterion or not isinstance(status, str) or status not in (
                "satisfied", "not_satisfied", "uncertain"
            ):
                return {
                    "status": "invalid",
                    "requires_attention": True,
                    "error": "plan_audit_criterion_mismatch",
                    "steps": normalized_steps,
                }
            if status != "satisfied":
                all_satisfied = False
            criteria_results.append({
                "criterion": criterion,
                "status": status,
                "evidence": evidence,
            })
        normalized_steps.append({
            "id": expected["id"],
            "criteria": criteria_results,
        })

    return {
        "status": "passed" if all_satisfied else "needs_attention",
        "requires_attention": not all_satisfied,
        "error": "",
        "steps": normalized_steps,
        "criteria": normalized_plan_criteria,
        "scope": "model_auditor_assessment_not_ground_truth",
    }



def bind_plan_audit_to_execution_evidence(
    audit: object, plan: object, execution: object
) -> dict[str, Any]:
    """Downgrade model claims that cannot be grounded in durable step outputs.

    This is a conservative provenance gate, not semantic proof: a satisfied
    claim is retained only when its step completed and its quoted evidence is
    present verbatim in that step's recorded result. Global criteria must cite
    text present in at least one completed step result.
    """
    if not isinstance(audit, dict) or not isinstance(execution, dict):
        return {
            "status": "not_verifiable",
            "requires_attention": True,
            "error": "execution_evidence_unavailable",
            "scope": "verbatim_provenance_gate_not_semantic_proof",
        }
    try:
        validated = validate_plan_payload(plan)
    except (TypeError, ValueError, RecursionError):
        return {
            "status": "not_verifiable",
            "requires_attention": True,
            "error": "source_plan_invalid",
            "scope": "verbatim_provenance_gate_not_semantic_proof",
        }
    # The extractor can return compact error records (for example when the
    # audit marker is missing). Never let empty/malformed coverage pass via
    # Python's all([]) truth value.
    raw_audit_criteria = audit.get("criteria")
    raw_audit_steps = audit.get("steps")
    expected_plan_criteria = validated["acceptance_criteria"]
    expected_plan_steps = validated["steps"]
    if (
        not isinstance(audit.get("status"), str) or audit.get("status") not in ("passed", "needs_attention")
        or not isinstance(raw_audit_criteria, list)
        or len(raw_audit_criteria) != len(expected_plan_criteria)
        or not isinstance(raw_audit_steps, list)
        or len(raw_audit_steps) != len(expected_plan_steps)
    ):
        return {
            **audit,
            "status": "not_verifiable",
            "requires_attention": True,
            "error": "plan_audit_coverage_invalid",
            "execution_evidence": {
                "status": "not_verifiable",
                "scope": "verbatim_provenance_gate_not_semantic_proof",
            },
        }
    audit_statuses = [item.get("status") if isinstance(item, dict) else None for item in raw_audit_criteria]
    audit_statuses.extend(
        criterion.get("status")
        for step in raw_audit_steps if isinstance(step, dict)
        for criterion in (step.get("criteria") if isinstance(step.get("criteria"), list) else [])
        if isinstance(criterion, dict)
    )
    if any(status not in ("satisfied", "not_satisfied", "uncertain") for status in audit_statuses):
        return {
            **audit,
            "status": "not_verifiable",
            "requires_attention": True,
            "error": "plan_audit_criterion_status_invalid",
            "execution_evidence": {
                "status": "not_verifiable",
                "scope": "verbatim_provenance_gate_not_semantic_proof",
            },
        }
    expected_attention = any(status != "satisfied" for status in audit_statuses)
    if (
        audit.get("status") != ("needs_attention" if expected_attention else "passed")
        or audit.get("requires_attention") is not expected_attention
    ):
        return {
            **audit,
            "status": "not_verifiable",
            "requires_attention": True,
            "error": "plan_audit_summary_inconsistent",
            "execution_evidence": {
                "status": "not_verifiable",
                "scope": "verbatim_provenance_gate_not_semantic_proof",
            },
        }
    for expected_step, audit_step in zip(expected_plan_steps, raw_audit_steps):
        if (
            not isinstance(audit_step, dict)
            or audit_step.get("id") != expected_step["id"]
            or not isinstance(audit_step.get("criteria"), list)
            or len(audit_step["criteria"]) != len(expected_step["acceptance_criteria"])
        ):
            return {
                **audit,
                "status": "not_verifiable",
                "requires_attention": True,
                "error": "plan_audit_step_coverage_invalid",
                "execution_evidence": {
                    "status": "not_verifiable",
                    "scope": "verbatim_provenance_gate_not_semantic_proof",
                },
            }
        for expected_criterion, criterion in zip(
            expected_step["acceptance_criteria"], audit_step["criteria"]
        ):
            if (
                not isinstance(criterion, dict)
                or set(criterion) != {"criterion", "status", "evidence"}
                or criterion.get("criterion") != expected_criterion
                or not isinstance(criterion.get("status"), str)
                or criterion.get("status") not in ("satisfied", "not_satisfied", "uncertain")
                or not isinstance(criterion.get("evidence"), str)
                or not criterion["evidence"].strip()
                or len(criterion["evidence"]) > 1000
            ):
                return {
                    **audit,
                    "status": "not_verifiable",
                    "requires_attention": True,
                    "error": "plan_audit_criterion_record_invalid",
                    "execution_evidence": {
                        "status": "not_verifiable",
                        "scope": "verbatim_provenance_gate_not_semantic_proof",
                    },
                }
    for expected_criterion, criterion in zip(expected_plan_criteria, raw_audit_criteria):
        if (
            not isinstance(criterion, dict)
            or set(criterion) != {"criterion", "status", "evidence"}
            or criterion.get("criterion") != expected_criterion
            or not isinstance(criterion.get("status"), str)
            or criterion.get("status") not in ("satisfied", "not_satisfied", "uncertain")
            or not isinstance(criterion.get("evidence"), str)
            or not criterion["evidence"].strip()
            or len(criterion["evidence"]) > 1000
        ):
            return {
                **audit,
                "status": "not_verifiable",
                "requires_attention": True,
                "error": "plan_audit_global_criterion_record_invalid",
                "execution_evidence": {
                    "status": "not_verifiable",
                    "scope": "verbatim_provenance_gate_not_semantic_proof",
                },
            }

    raw_steps = execution.get("steps")
    if not isinstance(raw_steps, list) or len(raw_steps) != len(validated["steps"]):
        return {
            "status": "not_verifiable",
            "requires_attention": True,
            "error": "execution_step_coverage_incomplete",
            "scope": "verbatim_provenance_gate_not_semantic_proof",
        }
    execution_by_id: dict[str, dict[str, Any]] = {}
    for item in raw_steps:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            return {
                "status": "not_verifiable",
                "requires_attention": True,
                "error": "execution_step_record_invalid",
                "scope": "verbatim_provenance_gate_not_semantic_proof",
            }
        if item["id"] in execution_by_id:
            return {
                "status": "not_verifiable",
                "requires_attention": True,
                "error": "execution_step_duplicate",
                "scope": "verbatim_provenance_gate_not_semantic_proof",
            }
        execution_by_id[item["id"]] = item
    if set(execution_by_id) != {step["id"] for step in validated["steps"]}:
        return {
            "status": "not_verifiable",
            "requires_attention": True,
            "error": "execution_step_identity_mismatch",
            "scope": "verbatim_provenance_gate_not_semantic_proof",
        }

    result_text: dict[str, str] = {}
    for expected in validated["steps"]:
        record = execution_by_id[expected["id"]]
        result = record.get("result")
        if not isinstance(result, str):
            result = ""
        result_text[expected["id"]] = (
            result if record.get("status") == "completed" else ""
        )
    completed_results = [value for value in result_text.values() if value]
    updated = json.loads(json.dumps(audit, ensure_ascii=False))
    unsupported: list[dict[str, str]] = []

    for criterion in updated.get("criteria", []):
        if criterion.get("status") == "satisfied":
            evidence = criterion.get("evidence", "")
            if not isinstance(evidence, str) or not evidence.strip() or not any(evidence in result for result in completed_results):
                criterion["status"] = "uncertain"
                unsupported.append({
                    "scope": "global",
                    "criterion": str(criterion.get("criterion", "")),
                    "reason": "evidence_not_found_in_completed_step_outputs",
                })

    for step in updated.get("steps", []):
        step_id = step.get("id")
        completed_result = result_text.get(step_id, "")
        for criterion in step.get("criteria", []):
            if criterion.get("status") == "satisfied":
                evidence = criterion.get("evidence", "")
                if (
                    not completed_result
                    or not isinstance(evidence, str)
                    or not evidence.strip()
                    or evidence not in completed_result
                ):
                    criterion["status"] = "uncertain"
                    unsupported.append({
                        "scope": "step",
                        "step_id": str(step_id),
                        "criterion": str(criterion.get("criterion", "")),
                        "reason": "evidence_not_found_in_completed_step_output",
                    })

    all_satisfied = all(
        item.get("status") == "satisfied"
        for item in updated.get("criteria", [])
    ) and all(
        criterion.get("status") == "satisfied"
        for step in updated.get("steps", [])
        for criterion in step.get("criteria", [])
    )
    updated["status"] = "passed" if all_satisfied else "needs_attention"
    updated["requires_attention"] = not all_satisfied
    updated["execution_evidence"] = {
        "status": "grounded" if not unsupported else "insufficient",
        "unsupported_claims": unsupported,
        "scope": "verbatim_provenance_gate_not_semantic_proof",
    }
    updated["scope"] = "model_assessment_with_execution_output_provenance_gate_not_ground_truth"
    return updated
