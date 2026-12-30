"""Exact inference for explicitly supplied finite binary causal networks.

The engine evaluates user-provided DAG and conditional probability tables. It does
not learn parameters or establish that the supplied graph is causally correct.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from typing import Any

from omnia_causal import CausalGraphError, validate_causal_graph


_MAX_NODES = 12
_MAX_EDGES = 32
_MAX_PARENTS = 6
_MAX_QUERY_ASSIGNMENTS = 1 << _MAX_NODES


class CausalInferenceError(ValueError):
    """Raised when a supplied probabilistic causal model is incomplete or invalid."""


def infer_binary_causal_probability(
    nodes: list[str],
    edges: list[tuple[str, str]],
    cpts: list[dict[str, Any]],
    target: str,
    evidence: dict[str, bool] | None = None,
    interventions: dict[str, bool] | None = None,
) -> dict[str, Any]:
    """Compute exact P(target=True | evidence, do(interventions)) by enumeration."""
    if not isinstance(nodes, list) or not 1 <= len(nodes) <= _MAX_NODES:
        raise CausalInferenceError(f"nodes must contain 1 to {_MAX_NODES} variables")
    if not isinstance(edges, list) or len(edges) > _MAX_EDGES:
        raise CausalInferenceError(f"edges must contain at most {_MAX_EDGES} pairs")
    try:
        validate_causal_graph(nodes, edges, target, target)
    except CausalGraphError as exc:
        raise CausalInferenceError(str(exc)) from exc

    if not isinstance(target, str) or target not in set(nodes):
        raise CausalInferenceError("target must be a declared variable")

    def validate_assignment(value: object, label: str) -> dict[str, bool]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise CausalInferenceError(f"{label} must be an object of boolean assignments")
        result: dict[str, bool] = {}
        for key, state in value.items():
            if not isinstance(key, str) or key not in set(nodes):
                raise CausalInferenceError(f"{label} contains an undeclared variable")
            if not isinstance(state, bool):
                raise CausalInferenceError(f"{label} values must be booleans")
            result[key] = state
        return result

    observed = validate_assignment(evidence, "evidence")
    forced = validate_assignment(interventions, "interventions")
    if any(observed[node] != forced[node] for node in set(observed) & set(forced)):
        raise CausalInferenceError("Evidence conflicts with an intervention")

    parents: dict[str, tuple[str, ...]] = {node: tuple() for node in nodes}
    parent_sets: dict[str, set[str]] = {node: set() for node in nodes}
    for cause, effect in edges:
        parent_sets[effect].add(cause)
    for node in nodes:
        if len(parent_sets[node]) > _MAX_PARENTS:
            raise CausalInferenceError(
                f"{node} has more than {_MAX_PARENTS} parents; exact CPT enumeration is bounded"
            )
        parents[node] = tuple(sorted(parent_sets[node]))

    if not isinstance(cpts, list) or len(cpts) != len(nodes):
        raise CausalInferenceError("Exactly one conditional probability table is required per variable")
    cpt_by_node: dict[str, dict[tuple[bool, ...], float]] = {}
    for table in cpts:
        if not isinstance(table, dict) or set(table) != {"node", "rows"}:
            raise CausalInferenceError("Each CPT must contain exactly node and rows")
        node = table["node"]
        rows = table["rows"]
        if not isinstance(node, str) or node not in parent_sets or node in cpt_by_node:
            raise CausalInferenceError("CPT node identifiers must be unique declared variables")
        if not isinstance(rows, list) or len(rows) > (1 << len(parents[node])):
            raise CausalInferenceError(f"CPT rows for {node} exceed the complete parent assignment count")
        expected_parents = set(parents[node])
        entries: dict[tuple[bool, ...], float] = {}
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"when", "probability_true"}:
                raise CausalInferenceError("Each CPT row must contain when and probability_true")
            conditions = row["when"]
            probability = row["probability_true"]
            if not isinstance(conditions, dict) or set(conditions) != expected_parents:
                raise CausalInferenceError(f"CPT row for {node} must assign every direct parent exactly once")
            if any(not isinstance(value, bool) for value in conditions.values()):
                raise CausalInferenceError("CPT parent states must be booleans")
            if isinstance(probability, bool) or not isinstance(probability, (int, float)):
                raise CausalInferenceError("CPT probabilities must be numeric")
            try:
                probability = float(probability)
            except (OverflowError, TypeError, ValueError) as exc:
                raise CausalInferenceError(
                    "CPT probabilities must be finite values from 0 to 1"
                ) from exc
            if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
                raise CausalInferenceError("CPT probabilities must be finite values from 0 to 1")
            key = tuple(conditions[parent] for parent in parents[node])
            if key in entries:
                raise CausalInferenceError(f"CPT for {node} contains a duplicate parent assignment")
            entries[key] = probability
        expected_count = 1 << len(parents[node])
        if len(entries) != expected_count:
            raise CausalInferenceError(
                f"CPT for {node} is incomplete: expected {expected_count} unique parent assignments"
            )
        cpt_by_node[node] = entries

    if set(cpt_by_node) != set(nodes):
        raise CausalInferenceError("Every declared variable must have exactly one CPT")

    log_zero = float("-inf")

    def log_add_exp(left: float, right: float) -> float:
        if left == log_zero:
            return right
        if right == log_zero:
            return left
        maximum = max(left, right)
        return maximum + math.log(math.exp(left - maximum) + math.exp(right - maximum))

    log_numerator = log_zero
    log_denominator = log_zero
    assignments_checked = 0
    ordered_nodes = list(nodes)
    for states in itertools.product((False, True), repeat=len(ordered_nodes)):
        assignment = dict(zip(ordered_nodes, states))
        if any(assignment[name] is not value for name, value in observed.items()):
            continue
        assignments_checked += 1
        log_joint_probability = 0.0
        for node in ordered_nodes:
            if node in forced:
                if assignment[node] is not forced[node]:
                    log_joint_probability = log_zero
                    break
                # The intervention replaces this node's observational mechanism.
                continue
            parent_key = tuple(assignment[parent] for parent in parents[node])
            probability_true = cpt_by_node[node][parent_key]
            factor = probability_true if assignment[node] else 1.0 - probability_true
            if factor <= 0.0:
                log_joint_probability = log_zero
                break
            log_joint_probability += math.log(factor)
        if log_joint_probability == log_zero:
            continue
        log_denominator = log_add_exp(log_denominator, log_joint_probability)
        if assignment[target]:
            log_numerator = log_add_exp(log_numerator, log_joint_probability)

    if log_denominator == log_zero:
        raise CausalInferenceError("Evidence has zero probability under the supplied model and interventions")

    canonical_cpts = []
    for node in sorted(nodes):
        canonical_rows = [
            {
                "when": {
                    parent: state
                    for parent, state in zip(parents[node], parent_assignment)
                },
                "probability_true": cpt_by_node[node][parent_assignment],
            }
            for parent_assignment in sorted(cpt_by_node[node])
        ]
        canonical_cpts.append({"node": node, "rows": canonical_rows})
    model_payload = {
        "schema": "omnia-binary-causal-model-v1",
        "nodes": sorted(nodes),
        "edges": [list(edge) for edge in sorted(tuple(edge) for edge in edges)],
        "cpts": canonical_cpts,
    }
    model_fingerprint = hashlib.sha256(
        json.dumps(
            model_payload, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    inference_payload = {
        "schema": "omnia-binary-causal-inference-v1",
        "model_fingerprint": model_fingerprint,
        "target": target,
        "evidence": observed,
        "interventions": forced,
    }
    inference_fingerprint = hashlib.sha256(
        json.dumps(
            inference_payload, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()

    # Log-sum-exp preserves posterior ratios when the evidence probability is
    # smaller than the minimum representable floating-point value.
    probability_true = (
        math.exp(log_numerator - log_denominator)
        if log_numerator != log_zero else 0.0
    )
    probability_true = min(1.0, max(0.0, probability_true))
    evidence_log_probability = min(0.0, log_denominator)
    evidence_probability = math.exp(evidence_log_probability)
    return {
        "status": "exact_binary_inference",
        "inference_version": "omnia-binary-causal-inference-v1",
        "model_fingerprint": model_fingerprint,
        "inference_fingerprint": inference_fingerprint,
        "target": target,
        "probability_true": probability_true,
        "probability_false": 1.0 - probability_true,
        "evidence": observed,
        "interventions": forced,
        "evidence_probability_under_intervention": evidence_probability,
        "evidence_log_probability_under_intervention": round(evidence_log_probability, 12),
        "assignments_checked": assignments_checked,
        "model_node_count": len(nodes),
        "scope": (
            "exact_probability_within_user_supplied_binary_dag_and_cpts; "
            "not_learned_from_data; causal_validity_and_parameter_calibration_not_verified"
        ),
    }

def compare_binary_intervention_effect(
    nodes: list[str],
    edges: list[tuple[str, str]],
    cpts: list[dict[str, Any]],
    target: str,
    intervention_variable: str,
) -> dict[str, Any]:
    """Compare target risk under do(X=True) and do(X=False), without conditioning."""
    if (
        not isinstance(nodes, list)
        or not isinstance(intervention_variable, str)
        or intervention_variable not in nodes
    ):
        raise CausalInferenceError("intervention_variable must be a declared variable")
    treated = infer_binary_causal_probability(
        nodes, edges, cpts, target, interventions={intervention_variable: True}
    )
    baseline = infer_binary_causal_probability(
        nodes, edges, cpts, target, interventions={intervention_variable: False}
    )
    treated_risk = float(treated["probability_true"])
    baseline_risk = float(baseline["probability_true"])
    risk_difference = treated_risk - baseline_risk
    risk_ratio = treated_risk / baseline_risk if baseline_risk > 0.0 else None
    ratio_finite = risk_ratio is not None and math.isfinite(risk_ratio)
    direction = (
        "increased" if risk_difference > 0.0
        else "decreased" if risk_difference < 0.0
        else "unchanged"
    )
    return {
        "status": "exact_intervention_effect_comparison",
        "model_fingerprint": treated["model_fingerprint"],
        "target": target,
        "intervention_variable": intervention_variable,
        "risk_under_do_true": treated_risk,
        "risk_under_do_false": baseline_risk,
        "risk_difference_true_minus_false": risk_difference,
        "risk_ratio_true_over_false": risk_ratio if ratio_finite else None,
        "effect_direction": direction,
        "risk_ratio_status": (
            "defined" if ratio_finite
            else "undefined_zero_baseline_risk" if baseline_risk == 0.0
            else "overflow_outside_finite_float_range"
        ),
        "scope": (
            "exact_intervention_comparison_within_user_supplied_binary_dag_and_cpts; "
            "unconditional_population_model_comparison_not_empirically_identified; "
            "causal_validity_and_parameter_calibration_not_verified"
        ),
    }

