import copy

import pytest

from learning_strategy_manifest import load_learning_strategy_manifest


def valid_manifest():
    return {
        "schema_version": 1,
        "strategy_id": "lexical-postgres",
        "version": "1.0.0",
        "description": "Baseline PostgreSQL full-text retrieval ranking",
        "retrieval_mode": "postgres_fts",
        "parameters": {
            "candidate_limit": 300,
            "result_limit": 12,
            "coverage_weight": 0.55,
            "density_weight": 0.20,
            "full_text_weight": 0.25,
            "minimum_score": 0.12,
        },
    }


def test_manifest_normalizes_and_fingerprints_canonical_content():
    source = valid_manifest()
    first = load_learning_strategy_manifest(source)
    reordered = copy.deepcopy(source)
    reordered["parameters"] = dict(reversed(list(reordered["parameters"].items())))
    second = load_learning_strategy_manifest(reordered)
    assert first["fingerprint"] == second["fingerprint"]
    assert len(first["fingerprint"]) == 64


def test_manifest_fingerprint_changes_when_parameter_changes():
    source = valid_manifest()
    original = load_learning_strategy_manifest(source)["fingerprint"]
    source["parameters"]["minimum_score"] = 0.13
    assert load_learning_strategy_manifest(source)["fingerprint"] != original


@pytest.mark.parametrize("bad", [None, [], "manifest", 1])
def test_manifest_requires_object(bad):
    with pytest.raises(ValueError, match="JSON object"):
        load_learning_strategy_manifest(bad)


@pytest.mark.parametrize("bad_version", [True, 0, 2, "1"])
def test_manifest_rejects_unsupported_schema_version(bad_version):
    source = valid_manifest()
    source["schema_version"] = bad_version
    with pytest.raises(ValueError, match="schema_version"):
        load_learning_strategy_manifest(source)


@pytest.mark.parametrize("bad_version", ["1", "v1.0.0", "1.0", "1.0.0.1", "1.0.0 ", "1." + "0" * 130 + ".0"])
def test_manifest_requires_semantic_strategy_version(bad_version):
    source = valid_manifest()
    source["version"] = bad_version
    with pytest.raises(ValueError, match="semantic version"):
        load_learning_strategy_manifest(source)


@pytest.mark.parametrize("bad_limit", [True, 0, -1, 301, 1.5])
def test_manifest_rejects_invalid_candidate_limit(bad_limit):
    source = valid_manifest()
    source["parameters"]["candidate_limit"] = bad_limit
    with pytest.raises(ValueError, match="candidate_limit"):
        load_learning_strategy_manifest(source)


@pytest.mark.parametrize("bad_limit", [True, 0, 13, 1.5])
def test_manifest_rejects_invalid_result_limit(bad_limit):
    source = valid_manifest()
    source["parameters"]["result_limit"] = bad_limit
    with pytest.raises(ValueError, match="result_limit"):
        load_learning_strategy_manifest(source)


@pytest.mark.parametrize("bad_weight", [True, -0.1, 1.1, float("nan"), float("inf")])
def test_manifest_rejects_invalid_weights(bad_weight):
    source = valid_manifest()
    source["parameters"]["coverage_weight"] = bad_weight
    with pytest.raises(ValueError, match="coverage_weight"):
        load_learning_strategy_manifest(source)


def test_manifest_normalizes_weights_within_float_tolerance():
    source = valid_manifest()
    source["parameters"]["coverage_weight"] = 0.5500002

    result = load_learning_strategy_manifest(source)
    weights = result["parameters"]

    assert sum(weights[name] for name in (
        "coverage_weight", "density_weight", "full_text_weight"
    )) == pytest.approx(1.0)
    assert weights["coverage_weight"] == pytest.approx(0.5500002 / 1.0000002)


def test_manifest_requires_weights_to_sum_to_one():
    source = valid_manifest()
    source["parameters"]["density_weight"] = 0.3
    with pytest.raises(ValueError, match="sum to 1"):
        load_learning_strategy_manifest(source)


def test_manifest_rejects_unknown_retrieval_modes_and_fields():
    source = valid_manifest()
    source["retrieval_mode"] = "arbitrary_code"
    with pytest.raises(ValueError, match="retrieval_mode"):
        load_learning_strategy_manifest(source)

    source = valid_manifest()
    source["parameters"]["python"] = "run me"
    with pytest.raises(ValueError, match="exactly"):
        load_learning_strategy_manifest(source)

def test_manifest_rejects_integer_weight_that_overflows_float_conversion():
    source = valid_manifest()
    source["parameters"]["coverage_weight"] = 10 ** 10000

    with pytest.raises(ValueError, match="coverage_weight must be a finite number"):
        load_learning_strategy_manifest(source)

