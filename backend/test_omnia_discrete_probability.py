import pytest

from omnia_discrete_probability import (
    DiscreteCausalInferenceError,
    infer_finite_discrete_causal_probability,
    compare_finite_discrete_intervention_effect,
)


NODES = ["Weather", "Traffic"]
DOMAINS = {
    "Weather": ["sunny", "rainy"],
    "Traffic": ["heavy", "light"],
}
EDGES = [("Weather", "Traffic")]
CPTS = [
    {
        "node": "Weather",
        "rows": [{
            "when": {},
            "probabilities": {"sunny": 0.7, "rainy": 0.3},
        }],
    },
    {
        "node": "Traffic",
        "rows": [
            {
                "when": {"Weather": "sunny"},
                "probabilities": {"heavy": 0.2, "light": 0.8},
            },
            {
                "when": {"Weather": "rainy"},
                "probabilities": {"heavy": 0.8, "light": 0.2},
            },
        ],
    },
]


def test_exact_finite_discrete_inference_returns_target_distribution():
    result = infer_finite_discrete_causal_probability(
        NODES, DOMAINS, EDGES, CPTS, "Traffic"
    )

    assert result["status"] == "exact_finite_discrete_inference"
    assert result["distribution"]["heavy"] == pytest.approx(0.38)
    assert result["distribution"]["light"] == pytest.approx(0.62)
    assert sum(result["distribution"].values()) == pytest.approx(1.0)
    assert result["joint_assignment_space"] == 4


def test_observational_evidence_updates_discrete_parent_posterior():
    result = infer_finite_discrete_causal_probability(
        NODES, DOMAINS, EDGES, CPTS, "Weather", evidence={"Traffic": "heavy"}
    )

    assert result["distribution"]["rainy"] == pytest.approx(0.24 / 0.38)
    assert result["distribution"]["sunny"] == pytest.approx(0.14 / 0.38)
    assert result["evidence_probability_under_intervention"] == pytest.approx(0.38)


def test_discrete_do_intervention_replaces_the_parent_mechanism():
    result = infer_finite_discrete_causal_probability(
        NODES, DOMAINS, EDGES, CPTS, "Traffic",
        interventions={"Weather": "rainy"},
    )

    assert result["distribution"]["heavy"] == pytest.approx(0.8)
    assert result["distribution"]["light"] == pytest.approx(0.2)


def test_discrete_inference_normalizes_rows_within_float_tolerance():
    near_normalized = [
        {
            "node": "Weather",
            "rows": [{
                "when": {},
                "probabilities": {"sunny": 0.7000000002, "rainy": 0.3},
            }],
        },
        {
            "node": "Traffic",
            "rows": [
                {
                    "when": {"Weather": "sunny"},
                    "probabilities": {"heavy": 0.2, "light": 0.8000000002},
                },
                CPTS[1]["rows"][1],
            ],
        },
    ]

    result = infer_finite_discrete_causal_probability(
        NODES, DOMAINS, EDGES, near_normalized, "Traffic"
    )

    expected_sunny = 0.7000000002 / 1.0000000002
    expected_heavy = expected_sunny * (0.2 / 1.0000000002) + (1.0 - expected_sunny) * 0.8
    assert result["distribution"]["heavy"] == pytest.approx(expected_heavy)
    assert sum(result["distribution"].values()) == pytest.approx(1.0)
    assert result["evidence_probability_under_intervention"] == pytest.approx(1.0)


def test_discrete_inference_rejects_cpt_probabilities_that_do_not_sum_to_one():
    invalid = [
        CPTS[0],
        {
            "node": "Traffic",
            "rows": [
                {"when": {"Weather": "sunny"}, "probabilities": {"heavy": 0.2, "light": 0.7}},
                {"when": {"Weather": "rainy"}, "probabilities": {"heavy": 0.8, "light": 0.2}},
            ],
        },
    ]
    with pytest.raises(DiscreteCausalInferenceError, match="sum to 1"):
        infer_finite_discrete_causal_probability(NODES, DOMAINS, EDGES, invalid, "Traffic")


def test_discrete_inference_rejects_incomplete_and_duplicate_cpt_parent_rows():
    incomplete = [
        CPTS[0],
        {"node": "Traffic", "rows": [CPTS[1]["rows"][0]]},
    ]
    with pytest.raises(DiscreteCausalInferenceError, match="incomplete"):
        infer_finite_discrete_causal_probability(NODES, DOMAINS, EDGES, incomplete, "Traffic")

    duplicate = [
        CPTS[0],
        {"node": "Traffic", "rows": [CPTS[1]["rows"][0], CPTS[1]["rows"][0]]},
    ]
    with pytest.raises(DiscreteCausalInferenceError, match="duplicate"):
        infer_finite_discrete_causal_probability(NODES, DOMAINS, EDGES, duplicate, "Traffic")


def test_discrete_inference_rejects_unknown_parent_states_and_target_states():
    invalid = [
        CPTS[0],
        {
            "node": "Traffic",
            "rows": [
                {"when": {"Weather": "storm"}, "probabilities": {"heavy": 0.2, "light": 0.8}},
                CPTS[1]["rows"][1],
            ],
        },
    ]
    with pytest.raises(DiscreteCausalInferenceError, match="unknown state"):
        infer_finite_discrete_causal_probability(NODES, DOMAINS, EDGES, invalid, "Traffic")

    with pytest.raises(DiscreteCausalInferenceError, match="outside the variable domain"):
        infer_finite_discrete_causal_probability(
            NODES, DOMAINS, EDGES, CPTS, "Traffic", evidence={"Weather": "storm"}
        )


def test_discrete_inference_rejects_intervention_evidence_conflicts_and_impossible_evidence():
    with pytest.raises(DiscreteCausalInferenceError, match="conflicts"):
        infer_finite_discrete_causal_probability(
            NODES, DOMAINS, EDGES, CPTS, "Traffic",
            evidence={"Weather": "sunny"},
            interventions={"Weather": "rainy"},
        )

    deterministic = [
        {
            "node": "Weather",
            "rows": [{"when": {}, "probabilities": {"sunny": 1.0, "rainy": 0.0}}],
        },
        {
            "node": "Traffic",
            "rows": [
                {"when": {"Weather": "sunny"}, "probabilities": {"heavy": 1.0, "light": 0.0}},
                {"when": {"Weather": "rainy"}, "probabilities": {"heavy": 0.0, "light": 1.0}},
            ],
        },
    ]
    with pytest.raises(DiscreteCausalInferenceError, match="zero probability"):
        infer_finite_discrete_causal_probability(
            NODES, DOMAINS, EDGES, deterministic, "Weather",
            evidence={"Traffic": "light"},
        )


def test_discrete_inference_rejects_joint_state_spaces_over_limit():
    nodes = [f"V{index}" for index in range(12)]
    domains = {node: ["a", "b", "c", "d"] for node in nodes}
    cpts = [
        {
            "node": node,
            "rows": [{
                "when": {},
                "probabilities": {"a": 0.25, "b": 0.25, "c": 0.25, "d": 0.25},
            }],
        }
        for node in nodes
    ]
    with pytest.raises(DiscreteCausalInferenceError, match="assignment limit"):
        infer_finite_discrete_causal_probability(nodes, domains, [], cpts, nodes[0])


def test_discrete_inference_uses_log_space_for_rare_evidence():
    nodes = [f"X{index}" for index in range(12)]
    domains = {node: ["false", "true"] for node in nodes}
    cpts = []
    for node in nodes:
        probability_true = 0.3 if node == "X0" else 1e-100
        cpts.append({
            "node": node,
            "rows": [{
                "when": {},
                "probabilities": {
                    "false": 1.0 - probability_true,
                    "true": probability_true,
                },
            }],
        })
    evidence = {node: "true" for node in nodes[1:]}

    result = infer_finite_discrete_causal_probability(
        nodes, domains, [], cpts, "X0", evidence=evidence
    )

    assert result["distribution"]["true"] == pytest.approx(0.3)
    assert result["evidence_probability_under_intervention"] == 0.0
    assert result["evidence_log_probability_under_intervention"] < -700


def test_discrete_model_fingerprint_is_stable_under_reordered_inputs():
    first = infer_finite_discrete_causal_probability(
        NODES, DOMAINS, EDGES, CPTS, "Traffic"
    )
    reordered = infer_finite_discrete_causal_probability(
        ["Traffic", "Weather"],
        {"Traffic": ["light", "heavy"], "Weather": ["rainy", "sunny"]},
        EDGES,
        [
            {"node": "Traffic", "rows": list(reversed(CPTS[1]["rows"]))},
            CPTS[0],
        ],
        "Traffic",
    )

    assert first["model_fingerprint"] == reordered["model_fingerprint"]
    assert first["inference_fingerprint"] == reordered["inference_fingerprint"]

def test_discrete_intervention_effect_compares_each_target_state_unconditionally():
    result = compare_finite_discrete_intervention_effect(
        NODES, DOMAINS, EDGES, CPTS, "Traffic",
        intervention_variable="Weather",
        baseline_state="sunny",
        intervention_state="rainy",
    )

    assert result["status"] == "exact_finite_discrete_intervention_comparison"
    assert result["distribution_under_baseline"] == {"heavy": 0.2, "light": 0.8}
    assert result["distribution_under_intervention"] == {"heavy": 0.8, "light": 0.2}
    assert result["state_effects"]["heavy"]["probability_difference"] == pytest.approx(0.6)
    assert result["state_effects"]["heavy"]["probability_ratio"] == pytest.approx(4.0)
    assert result["state_effects"]["light"]["probability_difference"] == pytest.approx(-0.6)
    assert result["state_effects"]["light"]["probability_ratio"] == pytest.approx(0.25)
    assert result["conditioning"] == "unconditional_population_model_no_observational_evidence"


def test_discrete_intervention_effect_marks_zero_baseline_ratio_undefined():
    nodes = ["A"]
    domains = {"A": ["off", "on"]}
    cpts = [{
        "node": "A",
        "rows": [{"when": {}, "probabilities": {"off": 1.0, "on": 0.0}}],
    }]
    result = compare_finite_discrete_intervention_effect(
        nodes, domains, [], cpts, "A", "A", "off", "on"
    )

    assert result["state_effects"]["on"]["probability_difference"] == pytest.approx(1.0)
    assert result["state_effects"]["on"]["probability_ratio"] is None
    assert result["state_effects"]["on"]["ratio_status"] == "undefined_zero_baseline_probability"


def test_discrete_intervention_effect_rejects_identical_or_unknown_states():
    with pytest.raises(DiscreteCausalInferenceError, match="different"):
        compare_finite_discrete_intervention_effect(
            NODES, DOMAINS, EDGES, CPTS, "Traffic", "Weather", "sunny", "sunny"
        )
    with pytest.raises(DiscreteCausalInferenceError, match="domain"):
        compare_finite_discrete_intervention_effect(
            NODES, DOMAINS, EDGES, CPTS, "Traffic", "Weather", "sunny", "storm"
        )



def test_discrete_inference_rejects_integer_probabilities_that_overflow_float_conversion():
    oversized_probability = 10 ** 10000
    invalid = [
        {
            "node": "Weather",
            "rows": [{
                "when": {},
                "probabilities": {"sunny": oversized_probability, "rainy": 0},
            }],
        },
        CPTS[1],
    ]

    with pytest.raises(DiscreteCausalInferenceError, match="finite values from 0 to 1"):
        infer_finite_discrete_causal_probability(
            NODES, DOMAINS, EDGES, invalid, "Traffic"
        )


def test_discrete_inference_rejects_unhashable_node_identifiers_cleanly():
    with pytest.raises(DiscreteCausalInferenceError, match="Node identifiers"):
        infer_finite_discrete_causal_probability(
            ["Weather", ["Traffic"]],
            {"Weather": ["sunny", "rainy"]},
            [],
            [],
            "Weather",
        )


@pytest.mark.parametrize("invalid_probability", [None, object(), {"not": "numeric"}])
def test_discrete_inference_rejects_nonnumeric_cpt_probabilities_cleanly(invalid_probability):
    invalid = [
        {
            "node": "Weather",
            "rows": [{
                "when": {},
                "probabilities": {"sunny": invalid_probability, "rainy": 0},
            }],
        },
        CPTS[1],
    ]

    with pytest.raises(DiscreteCausalInferenceError, match="numeric|finite values from 0 to 1"):
        infer_finite_discrete_causal_probability(
            NODES, DOMAINS, EDGES, invalid, "Traffic"
        )


def test_discrete_intervention_comparison_rejects_malformed_identifiers_and_states():
    with pytest.raises(DiscreteCausalInferenceError, match="intervention_variable"):
        compare_finite_discrete_intervention_effect(
            NODES, DOMAINS, EDGES, CPTS, "Traffic", [], "sunny", "rainy"
        )

    with pytest.raises(DiscreteCausalInferenceError, match="baseline_state"):
        compare_finite_discrete_intervention_effect(
            NODES, DOMAINS, EDGES, CPTS, "Traffic", "Weather", ["sunny"], "rainy"
        )

    malformed_domains = {
        "Weather": [["sunny"], "rainy"],
        "Traffic": ["heavy", "light"],
    }
    with pytest.raises(DiscreteCausalInferenceError, match="baseline_state"):
        compare_finite_discrete_intervention_effect(
            NODES, malformed_domains, EDGES, CPTS, "Traffic",
            "Weather", "sunny", "rainy",
        )


def test_discrete_intervention_comparison_bounds_domain_before_scanning_states():
    oversized_domains = {
        "Weather": ["sunny", "rainy", "cloudy", "snowy", "windy"],
        "Traffic": ["heavy", "light"],
    }

    with pytest.raises(DiscreteCausalInferenceError, match="2 to 4 states"):
        compare_finite_discrete_intervention_effect(
            NODES, oversized_domains, EDGES, CPTS, "Traffic",
            "Weather", "sunny", "rainy",
        )
