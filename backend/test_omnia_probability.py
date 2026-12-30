import pytest

from omnia_probability import CausalInferenceError, infer_binary_causal_probability


NODES = ["A", "B"]
EDGES = [("A", "B")]
CPTS = [
    {"node": "A", "rows": [{"when": {}, "probability_true": 0.2}]},
    {
        "node": "B",
        "rows": [
            {"when": {"A": False}, "probability_true": 0.1},
            {"when": {"A": True}, "probability_true": 0.8},
        ],
    },
]


def test_exact_observational_inference_enumerates_joint_distribution():
    result = infer_binary_causal_probability(NODES, EDGES, CPTS, "B")

    assert result["status"] == "exact_binary_inference"
    assert result["probability_true"] == pytest.approx(0.24)
    assert result["probability_false"] == pytest.approx(0.76)
    assert result["evidence_probability_under_intervention"] == pytest.approx(1.0)
    assert result["assignments_checked"] == 4
    assert "not_learned_from_data" in result["scope"]


def test_do_intervention_replaces_observational_mechanism():
    high = infer_binary_causal_probability(
        NODES, EDGES, CPTS, "B", interventions={"A": True}
    )
    low = infer_binary_causal_probability(
        NODES, EDGES, CPTS, "B", interventions={"A": False}
    )

    assert high["probability_true"] == pytest.approx(0.8)
    assert low["probability_true"] == pytest.approx(0.1)
    assert high["evidence_probability_under_intervention"] == pytest.approx(1.0)


def test_observational_evidence_updates_parent_posterior():
    result = infer_binary_causal_probability(
        NODES, EDGES, CPTS, "A", evidence={"B": True}
    )

    assert result["probability_true"] == pytest.approx(2 / 3)
    assert result["evidence_probability_under_intervention"] == pytest.approx(0.24)
    assert result["assignments_checked"] == 2


def test_intervention_and_observation_on_same_variable_must_agree():
    with pytest.raises(CausalInferenceError, match="conflicts"):
        infer_binary_causal_probability(
            NODES, EDGES, CPTS, "B",
            evidence={"A": False},
            interventions={"A": True},
        )


def test_inference_rejects_incomplete_conditional_probability_table():
    incomplete = [
        CPTS[0],
        {"node": "B", "rows": [{"when": {"A": False}, "probability_true": 0.1}]},
    ]
    with pytest.raises(CausalInferenceError, match="incomplete"):
        infer_binary_causal_probability(NODES, EDGES, incomplete, "B")


def test_inference_rejects_duplicate_and_missing_cpt_nodes():
    with pytest.raises(CausalInferenceError, match="unique"):
        infer_binary_causal_probability(
            NODES, EDGES, [CPTS[0], CPTS[0]], "B"
        )


def test_inference_rejects_non_finite_and_out_of_range_probabilities():
    invalid = [
        {"node": "A", "rows": [{"when": {}, "probability_true": float("nan")}]},
        CPTS[1],
    ]
    with pytest.raises(CausalInferenceError, match="finite"):
        infer_binary_causal_probability(NODES, EDGES, invalid, "B")


def test_inference_rejects_zero_probability_evidence():
    deterministic = [
        {"node": "A", "rows": [{"when": {}, "probability_true": 0.0}]},
        {
            "node": "B",
            "rows": [
                {"when": {"A": False}, "probability_true": 0.0},
                {"when": {"A": True}, "probability_true": 1.0},
            ],
        },
    ]
    with pytest.raises(CausalInferenceError, match="zero probability"):
        infer_binary_causal_probability(
            NODES, EDGES, deterministic, "A", evidence={"B": True}
        )


def test_inference_rejects_cycles_before_probability_enumeration():
    with pytest.raises(CausalInferenceError, match="cycle"):
        infer_binary_causal_probability(
            ["A", "B"], [("A", "B"), ("B", "A")], CPTS, "A"
        )


def test_inference_rejects_unknown_cpt_parent_and_boolean_probability():
    invalid = [
        {"node": "A", "rows": [{"when": {"unknown": True}, "probability_true": 0.2}]},
        CPTS[1],
    ]
    with pytest.raises(CausalInferenceError, match="every direct parent"):
        infer_binary_causal_probability(NODES, EDGES, invalid, "B")

    invalid_probability = [
        CPTS[0],
        {
            "node": "B",
            "rows": [
                {"when": {"A": False}, "probability_true": False},
                {"when": {"A": True}, "probability_true": 0.8},
            ],
        },
    ]
    with pytest.raises(CausalInferenceError, match="numeric"):
        infer_binary_causal_probability(NODES, EDGES, invalid_probability, "B")

def test_log_space_inference_preserves_posterior_for_underflowing_evidence():
    nodes = [f"X{index}" for index in range(12)]
    cpts = [
        {
            "node": node,
            "rows": [{
                "when": {},
                "probability_true": 0.2 if node == "X0" else 1e-100,
            }],
        }
        for node in nodes
    ]
    evidence = {node: True for node in nodes[1:]}

    result = infer_binary_causal_probability(
        nodes, [], cpts, "X0", evidence=evidence
    )

    assert result["probability_true"] == pytest.approx(0.2)
    assert result["evidence_probability_under_intervention"] == 0.0
    assert result["evidence_log_probability_under_intervention"] < -700
    assert result["assignments_checked"] == 2

def test_intervention_effect_comparison_returns_risk_difference_and_ratio():
    from omnia_probability import compare_binary_intervention_effect

    result = compare_binary_intervention_effect(NODES, EDGES, CPTS, "B", "A")

    assert result["status"] == "exact_intervention_effect_comparison"
    assert result["risk_under_do_true"] == pytest.approx(0.8)
    assert result["risk_under_do_false"] == pytest.approx(0.1)
    assert result["risk_difference_true_minus_false"] == pytest.approx(0.7)
    assert result["risk_ratio_true_over_false"] == pytest.approx(8.0)
    assert result["effect_direction"] == "increased"
    assert "not_empirically_identified" in result["scope"]


def test_intervention_effect_comparison_marks_zero_baseline_risk_ratio_undefined():
    from omnia_probability import compare_binary_intervention_effect

    deterministic = [
        {"node": "A", "rows": [{"when": {}, "probability_true": 0.5}]},
        {
            "node": "B",
            "rows": [
                {"when": {"A": False}, "probability_true": 0.0},
                {"when": {"A": True}, "probability_true": 0.2},
            ],
        },
    ]
    result = compare_binary_intervention_effect(NODES, EDGES, deterministic, "B", "A")

    assert result["risk_difference_true_minus_false"] == pytest.approx(0.2)
    assert result["risk_ratio_true_over_false"] is None
    assert result["risk_ratio_status"] == "undefined_zero_baseline_risk"

def test_intervention_effect_comparison_preserves_small_risks_and_large_finite_ratio():
    from omnia_probability import compare_binary_intervention_effect

    rare = [
        {"node": "A", "rows": [{"when": {}, "probability_true": 0.5}]},
        {
            "node": "B",
            "rows": [
                {"when": {"A": False}, "probability_true": 1e-25},
                {"when": {"A": True}, "probability_true": 1e-20},
            ],
        },
    ]
    result = compare_binary_intervention_effect(NODES, EDGES, rare, "B", "A")

    assert result["risk_under_do_true"] == pytest.approx(1e-20)
    assert result["risk_under_do_false"] == pytest.approx(1e-25)
    assert result["risk_ratio_true_over_false"] == pytest.approx(1e5)
    assert result["risk_ratio_status"] == "defined"

def test_causal_model_fingerprints_are_canonical_across_input_order():
    reordered_nodes = ["B", "A"]
    reordered_edges = [("A", "B")]
    reordered_cpts = [
        {
            "node": "B",
            "rows": [
                {"when": {"A": True}, "probability_true": 0.8},
                {"when": {"A": False}, "probability_true": 0.1},
            ],
        },
        CPTS[0],
    ]

    first = infer_binary_causal_probability(NODES, EDGES, CPTS, "B")
    second = infer_binary_causal_probability(
        reordered_nodes, reordered_edges, reordered_cpts, "B"
    )

    assert first["model_fingerprint"] == second["model_fingerprint"]
    assert first["inference_fingerprint"] == second["inference_fingerprint"]
    assert len(first["model_fingerprint"]) == 64
    assert first["inference_version"] == "omnia-binary-causal-inference-v1"


def test_inference_fingerprint_changes_with_evidence_but_model_fingerprint_does_not():
    first = infer_binary_causal_probability(NODES, EDGES, CPTS, "B")
    second = infer_binary_causal_probability(
        NODES, EDGES, CPTS, "B", evidence={"A": True}
    )

    assert first["model_fingerprint"] == second["model_fingerprint"]
    assert first["inference_fingerprint"] != second["inference_fingerprint"]

def test_inference_rejects_integer_probabilities_that_overflow_float_conversion():
    invalid = [
        {
            "node": "A",
            "rows": [{"when": {}, "probability_true": 10 ** 10000}],
        },
        CPTS[1],
    ]

    with pytest.raises(CausalInferenceError, match="finite values from 0 to 1"):
        infer_binary_causal_probability(NODES, EDGES, invalid, "B")


def test_binary_intervention_comparison_rejects_malformed_node_identifiers_cleanly():
    from omnia_probability import compare_binary_intervention_effect

    with pytest.raises(CausalInferenceError, match="Node identifiers"):
        compare_binary_intervention_effect(
            ["A", ["B"]], [], [], "A", "A"
        )

def test_log_evidence_probability_preserves_small_deviation_from_one():
    probability_true = 1.0 - 1e-13
    model = [
        {
            "node": "A",
            "rows": [{"when": {}, "probability_true": probability_true}],
        }
    ]

    result = infer_binary_causal_probability(
        ["A"], [], model, "A", evidence={"A": True}
    )

    assert result["evidence_log_probability_under_intervention"] < 0.0
    assert result["evidence_log_probability_under_intervention"] == pytest.approx(
        __import__("math").log(probability_true), abs=1e-15
    )

