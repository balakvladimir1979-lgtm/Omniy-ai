"""Exact inference for bounded finite-state causal Bayesian networks."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from math import prod
from typing import Any

from omnia_causal import CausalGraphError, validate_causal_graph


_MAX_NODES = 12
_MAX_EDGES = 32
_MAX_STATES_PER_NODE = 4
_MAX_PARENTS = 4
_MAX_ASSIGNMENTS = 65536
_PROBABILITY_TOLERANCE = 1e-9


class DiscreteCausalInferenceError(ValueError):
    """Raised for malformed finite-state causal models or impossible evidence."""


def infer_finite_discrete_causal_probability(
    nodes: list[str],
    domains: dict[str, list[str]],
    edges: list[tuple[str, str]],
    cpts: list[dict[str, Any]],
    target: str,
    evidence: dict[str, str] | None = None,
    interventions: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compute exact target-state probabilities by bounded joint enumeration."""
    if not isinstance(nodes, list) or not 1 <= len(nodes) <= _MAX_NODES:
        raise DiscreteCausalInferenceError(f"nodes must contain 1 to {_MAX_NODES} variables")
    if not isinstance(edges, list) or len(edges) > _MAX_EDGES:
        raise DiscreteCausalInferenceError(f"edges must contain at most {_MAX_EDGES} pairs")
    # Validate node identifiers and graph structure before set-based membership
    # checks; malformed unhashable node values must fail as domain errors.
    try:
        validate_causal_graph(nodes, edges, target, target)
    except CausalGraphError as exc:
        raise DiscreteCausalInferenceError(str(exc)) from exc

    if not isinstance(domains, dict) or set(domains) != set(nodes):
        raise DiscreteCausalInferenceError("domains must define exactly one state list per declared variable")
    normalized_domains: dict[str, tuple[str, ...]] = {}
    for node in nodes:
        values = domains[node]
        if (
            not isinstance(values, list)
            or not 2 <= len(values) <= _MAX_STATES_PER_NODE
            or any(not isinstance(value, str) or not value.strip() or len(value) > 64 for value in values)
            or len(set(values)) != len(values)
        ):
            raise DiscreteCausalInferenceError(
                f"{node} must have 2 to {_MAX_STATES_PER_NODE} unique nonblank string states"
            )
        normalized_domains[node] = tuple(sorted(values))
    assignment_count = prod(len(normalized_domains[node]) for node in nodes)
    if assignment_count > _MAX_ASSIGNMENTS:
        raise DiscreteCausalInferenceError(
            f"joint state space exceeds the {_MAX_ASSIGNMENTS} assignment limit"
        )

    def validate_state_map(value: object, label: str) -> dict[str, str]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise DiscreteCausalInferenceError(f"{label} must map variables to declared states")
        result: dict[str, str] = {}
        for node, state in value.items():
            if not isinstance(node, str) or node not in normalized_domains:
                raise DiscreteCausalInferenceError(f"{label} contains an undeclared variable")
            if not isinstance(state, str) or state not in normalized_domains[node]:
                raise DiscreteCausalInferenceError(f"{label} contains a state outside the variable domain")
            result[node] = state
        return result

    observed = validate_state_map(evidence, "evidence")
    forced = validate_state_map(interventions, "interventions")
    if any(observed[node] != forced[node] for node in set(observed) & set(forced)):
        raise DiscreteCausalInferenceError("Evidence conflicts with an intervention")

    parent_sets: dict[str, set[str]] = {node: set() for node in nodes}
    for cause, effect in edges:
        parent_sets[effect].add(cause)
    parents: dict[str, tuple[str, ...]] = {}
    for node in nodes:
        if len(parent_sets[node]) > _MAX_PARENTS:
            raise DiscreteCausalInferenceError(
                f"{node} has more than {_MAX_PARENTS} parents; exact CPT enumeration is bounded"
            )
        parents[node] = tuple(sorted(parent_sets[node]))

    if not isinstance(cpts, list) or len(cpts) != len(nodes):
        raise DiscreteCausalInferenceError("Exactly one conditional probability table is required per variable")
    cpt_by_node: dict[str, dict[tuple[str, ...], dict[str, float]]] = {}
    for table in cpts:
        if not isinstance(table, dict) or set(table) != {"node", "rows"}:
            raise DiscreteCausalInferenceError("Each CPT must contain exactly node and rows")
        node, rows = table["node"], table["rows"]
        if not isinstance(node, str) or node not in normalized_domains or node in cpt_by_node:
            raise DiscreteCausalInferenceError("CPT node identifiers must be unique declared variables")
        expected_parents = set(parents[node])
        expected_rows = prod(len(normalized_domains[parent]) for parent in parents[node])
        if not isinstance(rows, list) or len(rows) != expected_rows:
            raise DiscreteCausalInferenceError(
                f"CPT for {node} is incomplete: expected {expected_rows} parent assignments"
            )
        entries: dict[tuple[str, ...], dict[str, float]] = {}
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"when", "probabilities"}:
                raise DiscreteCausalInferenceError("Each CPT row must contain when and probabilities")
            conditions, probabilities = row["when"], row["probabilities"]
            if not isinstance(conditions, dict) or set(conditions) != expected_parents:
                raise DiscreteCausalInferenceError(
                    f"CPT row for {node} must assign every direct parent exactly once"
                )
            if any(
                not isinstance(parent_state, str)
                or parent_state not in normalized_domains[parent]
                for parent, parent_state in conditions.items()
            ):
                raise DiscreteCausalInferenceError("CPT parent assignment contains an unknown state")
            if not isinstance(probabilities, dict) or set(probabilities) != set(normalized_domains[node]):
                raise DiscreteCausalInferenceError(
                    f"CPT probabilities for {node} must cover every state exactly once"
                )
            normalized_probabilities: dict[str, float] = {}
            for state, probability in probabilities.items():
                if isinstance(probability, bool) or not isinstance(probability, (int, float)):
                    raise DiscreteCausalInferenceError("CPT probabilities must be numeric")
                try:
                    probability = float(probability)
                except (OverflowError, TypeError, ValueError) as exc:
                    raise DiscreteCausalInferenceError(
                        "CPT probabilities must be finite values from 0 to 1"
                    ) from exc
                if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
                    raise DiscreteCausalInferenceError("CPT probabilities must be finite values from 0 to 1")
                normalized_probabilities[state] = probability
            total = math.fsum(normalized_probabilities.values())
            if not math.isclose(
                total, 1.0, rel_tol=_PROBABILITY_TOLERANCE,
                abs_tol=_PROBABILITY_TOLERANCE,
            ):
                raise DiscreteCausalInferenceError(
                    f"CPT probabilities for {node} must sum to 1 within {_PROBABILITY_TOLERANCE}"
                )
            # Accept harmless floating-point representation drift, but always
            # execute and fingerprint a genuinely normalized probability row.
            normalized_probabilities = {
                state: probability / total
                for state, probability in normalized_probabilities.items()
            }
            key = tuple(conditions[parent] for parent in parents[node])
            if key in entries:
                raise DiscreteCausalInferenceError(f"CPT for {node} contains a duplicate parent assignment")
            entries[key] = normalized_probabilities
        cpt_by_node[node] = entries

    if set(cpt_by_node) != set(nodes):
        raise DiscreteCausalInferenceError("Every declared variable must have exactly one CPT")

    log_zero = float("-inf")

    def log_add_exp(left: float, right: float) -> float:
        if left == log_zero:
            return right
        if right == log_zero:
            return left
        maximum = max(left, right)
        return maximum + math.log(math.exp(left - maximum) + math.exp(right - maximum))

    log_denominator = log_zero
    log_target_masses = {state: log_zero for state in normalized_domains[target]}
    assignments_checked = 0
    for states in itertools.product(*(normalized_domains[node] for node in nodes)):
        assignment = dict(zip(nodes, states))
        if any(assignment[node] != state for node, state in observed.items()):
            continue
        assignments_checked += 1
        log_joint = 0.0
        for node in nodes:
            if node in forced:
                if assignment[node] != forced[node]:
                    log_joint = log_zero
                    break
                continue
            parent_key = tuple(assignment[parent] for parent in parents[node])
            probability = cpt_by_node[node][parent_key][assignment[node]]
            if probability <= 0.0:
                log_joint = log_zero
                break
            log_joint += math.log(probability)
        if log_joint == log_zero:
            continue
        log_denominator = log_add_exp(log_denominator, log_joint)
        state = assignment[target]
        log_target_masses[state] = log_add_exp(log_target_masses[state], log_joint)

    if log_denominator == log_zero:
        raise DiscreteCausalInferenceError(
            "Evidence has zero probability under the supplied model and interventions"
        )

    distribution = {
        state: (
            math.exp(log_target_masses[state] - log_denominator)
            if log_target_masses[state] != log_zero else 0.0
        )
        for state in normalized_domains[target]
    }

    canonical_cpts = []
    for node in sorted(nodes):
        canonical_rows = []
        for parent_assignment in sorted(cpt_by_node[node]):
            canonical_rows.append({
                "when": {
                    parent: state
                    for parent, state in zip(parents[node], parent_assignment)
                },
                "probabilities": {
                    state: cpt_by_node[node][parent_assignment][state]
                    for state in normalized_domains[node]
                },
            })
        canonical_cpts.append({"node": node, "rows": canonical_rows})
    model_payload = {
        "schema": "omnia-finite-discrete-causal-model-v1",
        "nodes": sorted(nodes),
        "domains": {
            node: list(normalized_domains[node]) for node in sorted(nodes)
        },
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
        "schema": "omnia-finite-discrete-causal-inference-v1",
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
    log_evidence_probability = min(0.0, log_denominator)
    return {
        "status": "exact_finite_discrete_inference",
        "inference_version": "omnia-finite-discrete-causal-inference-v1",
        "model_fingerprint": model_fingerprint,
        "inference_fingerprint": inference_fingerprint,
        "target": target,
        "distribution": distribution,
        "evidence": observed,
        "interventions": forced,
        "evidence_probability_under_intervention": math.exp(log_evidence_probability),
        "evidence_log_probability_under_intervention": log_evidence_probability,
        "assignments_checked": assignments_checked,
        "joint_assignment_space": assignment_count,
        "model_node_count": len(nodes),
        "scope": (
            "exact_probability_within_user_supplied_finite_discrete_dag_and_cpts; "
            "not_learned_from_data; causal_validity_and_parameter_calibration_not_verified"
        ),
    }

def compare_finite_discrete_intervention_effect(
    nodes: list[str],
    domains: dict[str, list[str]],
    edges: list[tuple[str, str]],
    cpts: list[dict[str, Any]],
    target: str,
    intervention_variable: str,
    baseline_state: str,
    intervention_state: str,
) -> dict[str, Any]:
    """Compare every target-state probability under two explicit interventions.

    The comparison is unconditional: evidence is deliberately not accepted so
    observed post-intervention variables cannot be mistaken for population effects.
    """
    if (
        not isinstance(intervention_variable, str)
        or not isinstance(domains, dict)
        or intervention_variable not in domains
    ):
        raise DiscreteCausalInferenceError(
            "intervention_variable must be a declared variable with a finite domain"
        )
    states = domains[intervention_variable]
    # Bound the domain before scanning it or doing membership checks. The
    # inference engine supports at most four states per variable.
    if not isinstance(states, list) or not 2 <= len(states) <= _MAX_STATES_PER_NODE:
        raise DiscreteCausalInferenceError(
            f"intervention variable domain must contain 2 to {_MAX_STATES_PER_NODE} states"
        )
    if (
        any(not isinstance(state, str) for state in states)
        or not isinstance(baseline_state, str)
        or not isinstance(intervention_state, str)
        or baseline_state not in states
        or intervention_state not in states
    ):
        raise DiscreteCausalInferenceError(
            "baseline_state and intervention_state must belong to the intervention variable domain"
        )
    if baseline_state == intervention_state:
        raise DiscreteCausalInferenceError("baseline_state and intervention_state must be different")

    treated = infer_finite_discrete_causal_probability(
        nodes, domains, edges, cpts, target,
        interventions={intervention_variable: intervention_state},
    )
    baseline = infer_finite_discrete_causal_probability(
        nodes, domains, edges, cpts, target,
        interventions={intervention_variable: baseline_state},
    )
    if treated["model_fingerprint"] != baseline["model_fingerprint"]:
        raise DiscreteCausalInferenceError("Intervention comparisons must use the same canonical causal model")

    state_effects = {}
    for target_state in treated["distribution"]:
        treated_probability = float(treated["distribution"][target_state])
        baseline_probability = float(baseline["distribution"][target_state])
        difference = treated_probability - baseline_probability
        ratio = (
            treated_probability / baseline_probability
            if baseline_probability > 0.0 else None
        )
        ratio_finite = ratio is not None and math.isfinite(ratio)
        state_effects[target_state] = {
            "probability_under_intervention": treated_probability,
            "probability_under_baseline": baseline_probability,
            "probability_difference": difference,
            "probability_ratio": ratio if ratio_finite else None,
            "effect_direction": (
                "increased" if difference > 0.0
                else "decreased" if difference < 0.0
                else "unchanged"
            ),
            "ratio_status": (
                "defined" if ratio_finite
                else "undefined_zero_baseline_probability" if baseline_probability == 0.0
                else "overflow_outside_finite_float_range"
            ),
        }

    return {
        "status": "exact_finite_discrete_intervention_comparison",
        "model_fingerprint": treated["model_fingerprint"],
        "target": target,
        "intervention_variable": intervention_variable,
        "intervention_state": intervention_state,
        "baseline_state": baseline_state,
        "distribution_under_intervention": treated["distribution"],
        "distribution_under_baseline": baseline["distribution"],
        "state_effects": state_effects,
        "conditioning": "unconditional_population_model_no_observational_evidence",
        "scope": (
            "exact_intervention_comparison_within_user_supplied_finite_discrete_dag_and_cpts; "
            "not_empirically_identified; causal_validity_and_parameter_calibration_not_verified"
        ),
    }

