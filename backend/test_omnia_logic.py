import pytest

from omnia_logic import LogicSyntaxError, evaluate_argument


def test_conjunction_binds_more_tightly_than_disjunction():
    result = evaluate_argument(["A"], "A | B & C")

    assert result["status"] == "entailed"
    assert result["conclusion_entailed"] is True
    assert result["counterexample"] is None


def test_implication_is_right_associative():
    # A -> (B -> C) is true when A is false, regardless of B and C.
    result = evaluate_argument(["not A", "B", "not C"], "A -> B -> C")

    assert result["status"] == "entailed"
    assert result["premises_consistent"] is True


def test_negation_and_parentheses_are_evaluated_without_precedence_ambiguity():
    result = evaluate_argument(["A", "not B"], "not (A & B)")

    assert result["status"] == "entailed"


def test_iff_and_boolean_constants_have_expected_truth_semantics():
    assert evaluate_argument([], "true <-> (A | not A)")["status"] == "entailed"
    assert evaluate_argument([], "false <-> (A & not A)")["status"] == "entailed"


def test_inconsistent_premises_are_not_reported_as_valid_entailment():
    result = evaluate_argument(["A", "not A"], "B")

    assert result["status"] == "inconsistent_premises"
    assert result["premises_consistent"] is False
    assert result["conclusion_entailed"] is False
    assert result["counterexample"] is None


def test_counterexample_is_deterministic_and_reproducible():
    expected = {"A": True, "B": False}

    first = evaluate_argument(["A"], "B")
    second = evaluate_argument(["A"], "B")

    assert first["status"] == "not_entailed"
    assert first["counterexample"] == expected
    assert second["counterexample"] == expected


@pytest.mark.parametrize(
    "premises, conclusion",
    [
        (["A"], "A &"),
        (["A"], "(A | B"),
        (["A"], "A @ B"),
        (["A"], ""),
        (["A"], "A B"),
    ],
)
def test_malformed_formulas_fail_closed(premises, conclusion):
    with pytest.raises(LogicSyntaxError):
        evaluate_argument(premises, conclusion)


def test_variable_limit_is_enforced_across_all_premises_and_conclusion():
    variables = [f"V{index}" for index in range(13)]

    with pytest.raises(LogicSyntaxError, match="distinct variables"):
        evaluate_argument(variables[:12], variables[12])


def test_combined_formula_length_limit_is_enforced():
    with pytest.raises(LogicSyntaxError, match="total length"):
        evaluate_argument(["A" * 2000, "B" * 2000, "C" * 2000, "D" * 2000], "E")


def test_premise_count_limit_is_enforced():
    with pytest.raises(LogicSyntaxError, match="at most 50"):
        evaluate_argument(["A"] * 51, "A")


def test_formula_nesting_limit_is_enforced():
    deeply_nested = "(" * 101 + "A" + ")" * 101

    with pytest.raises(LogicSyntaxError, match="nesting"):
        evaluate_argument([], deeply_nested)
