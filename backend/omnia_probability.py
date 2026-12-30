"""Exact inference for explicitly supplied finite binary causal networks.

The engine evaluates user-provided DAG and conditional probability tables. It does
not learn parameters or establish that the supplied graph is causally correct.
"""
from __future__ import annotations

import itertools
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
            probability = float(probability)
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

    numerator = 0.0
    denominator = 0.0
    assignments_checked = 0
    ordered_nodes = list(nodes)
    for states in itertools.product((False, True), repeat=len(ordered_nodes)):
        assignment = dict(zip(ordered_nodes, states))
        if any(assignment[name] is not value for name, value in observed.items()):
            continue
        assignments_checked += 1
        joint_probability = 1.0
        for node in ordered_nodes:
            if node in forced:
                if assignment[node] is not forced[node]:
                    joint_probability = 0.0
                    break
                # The intervention replaces this node's observational mechanism.
                continue
            parent_key = tuple(assignment[parent] for parent in parents[node])
            probability_true = cpt_by_node[node][parent_key]
            joint_probability *= (
                probability_true if assignment[node] else 1.0 - probability_true
            )
            if joint_probability == 0.0:
                break
        if joint_probability == 0.0:
            continue
        denominator += joint_probability
        if assignment[target]:
            numerator += joint_probability

    if denominator <= 0.0:
        raise CausalInferenceError("Evidence has zero probability under the supplied model and interventions")

    probability_true = min(1.0, max(0.0, numerator / denominator))
    return {
        "status": "exact_binary_inference",
        "target": target,
        "probability_true": round(probability_true, 12),
        "probability_false": round(1.0 - probability_true, 12),
        "evidence": observed,
        "interventions": forced,
        "evidence_probability_under_intervention": round(denominator, 12),
        "assignments_checked": assignments_checked,
        "model_node_count": len(nodes),
        "scope": (
            "exact_probability_within_user_supplied_binary_dag_and_cpts; "
            "not_learned_from_data; causal_validity_and_parameter_calibration_not_verified"
        ),
    }
