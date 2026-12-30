import pytest

from learning_benchmark import (
    compare_ranking_sets, compare_ranking_suites, evaluate_ranking, evaluate_ranking_suite,
)


def test_perfect_ranking_scores_all_metrics_as_one():
    result = evaluate_ranking([1, 2, 3], [1, 2, 3], k=3)
    assert result == {
        "k": 3,
        "relevant_count": 3,
        "retrieved_count": 3,
        "hits_at_k": 3,
        "precision_at_k": 1.0,
        "recall_at_k": 1.0,
        "reciprocal_rank": 1.0,
        "ndcg_at_k": 1.0,
    }


def test_ranking_metrics_distinguish_relevant_positions():
    result = evaluate_ranking([10, 20], [99, 10, 20], k=3)
    assert result["hits_at_k"] == 2
    assert result["precision_at_k"] == pytest.approx(2 / 3)
    assert result["recall_at_k"] == 1.0
    assert result["reciprocal_rank"] == pytest.approx(1 / 2)
    assert 0.0 < result["ndcg_at_k"] < 1.0


def test_precision_penalizes_short_result_lists():
    result = evaluate_ranking([1, 2], [1], k=4)
    assert result["precision_at_k"] == 0.25
    assert result["recall_at_k"] == 0.5


def test_duplicate_results_are_counted_only_once():
    result = evaluate_ranking([7, 8], [7, 7, 7, 8], k=3)
    assert result["retrieved_count"] == 2
    assert result["hits_at_k"] == 2
    assert result["precision_at_k"] == pytest.approx(2 / 3)


def test_empty_relevance_set_returns_zero_quality_metrics():
    result = evaluate_ranking([], [1, 2], k=2)
    assert result["relevant_count"] == 0
    assert result["recall_at_k"] == 0.0
    assert result["reciprocal_rank"] == 0.0
    assert result["ndcg_at_k"] == 0.0


@pytest.mark.parametrize("k", [0, -1, 1.5, True, "3"])
def test_invalid_cutoff_is_rejected(k):
    with pytest.raises(ValueError, match="k must be a positive integer"):
        evaluate_ranking([1], [1], k=k)


@pytest.mark.parametrize("bad_id", [0, -1, 1.5, True, "1", None])
def test_invalid_relevance_ids_are_rejected(bad_id):
    with pytest.raises(ValueError, match="relevant_ids"):
        evaluate_ranking([bad_id], [1])


@pytest.mark.parametrize("bad_id", [0, -1, 1.5, True, "1", None])
def test_invalid_retrieved_ids_are_rejected(bad_id):
    with pytest.raises(ValueError, match="retrieved_ids"):
        evaluate_ranking([1], [bad_id])


def test_repeated_relevance_ids_do_not_inflate_recall_or_ndcg():
    result = evaluate_ranking([1, 1, 2], [1, 2], k=2)
    assert result["relevant_count"] == 2
    assert result["recall_at_k"] == 1.0
    assert result["ndcg_at_k"] == 1.0



def test_paired_comparison_passes_candidate_with_consistent_improvement():
    result = compare_ranking_sets(
        {"q2": [2], "q1": [1]},
        {"q1": [9, 1], "q2": [9, 2]},
        {"q1": [1, 9], "q2": [2, 9]},
        k=2,
    )
    assert result["passed"] is True
    assert result["regressed_queries"] == []
    assert result["deltas"]["precision_at_k"] == 0.0
    assert result["deltas"]["reciprocal_rank"] > 0
    assert result["deltas"]["ndcg_at_k"] > 0
    assert list(result["per_query"]) == ["q1", "q2"]


def test_paired_comparison_rejects_per_query_regression_hidden_by_macro_average():
    result = compare_ranking_sets(
        {"q1": [1], "q2": [2]},
        {"q1": [1], "q2": [9, 2]},
        {"q1": [9, 1], "q2": [2]},
        k=2,
    )
    assert result["passed"] is False
    assert result["regressed_queries"] == ["q1"]
    assert result["deltas"]["precision_at_k"] == 0.0
    assert result["deltas"]["reciprocal_rank"] == 0.0


def test_paired_comparison_allows_explicit_small_regression_tolerance():
    result = compare_ranking_sets(
        {"q1": [1]},
        {"q1": [1]},
        {"q1": [9, 1]},
        k=2,
        max_regression=0.5,
    )
    assert result["passed"] is True
    assert result["regressed_queries"] == []


@pytest.mark.parametrize(
    "relevant, baseline, candidate",
    [
        ({}, {}, {}),
        ({"q1": [1]}, {}, {"q1": [1]}),
        ({"q1": [1]}, {"q1": [1]}, {"q2": [1]}),
        ({"": [1]}, {"": [1]}, {"": [1]}),
    ],
)
def test_paired_comparison_rejects_mismatched_or_invalid_query_sets(
    relevant, baseline, candidate
):
    with pytest.raises(ValueError):
        compare_ranking_sets(relevant, baseline, candidate)


@pytest.mark.parametrize("tolerance", [-0.1, 1.1, float("nan"), float("inf"), True])
def test_paired_comparison_rejects_invalid_regression_tolerance(tolerance):
    with pytest.raises(ValueError, match="max_regression"):
        compare_ranking_sets(
            {"q1": [1]},
            {"q1": [1]},
            {"q1": [1]},
            max_regression=tolerance,
        )

def test_paired_comparison_rejects_integer_tolerance_that_overflows_float_conversion():
    with pytest.raises(ValueError, match="max_regression must be a finite number"):
        compare_ranking_sets(
            {"q1": [1]},
            {"q1": [1]},
            {"q1": [1]},
            max_regression=10 ** 10000,
        )



def test_ranking_metrics_reject_ids_outside_postgres_bigint_range():
    with pytest.raises(ValueError, match="relevant_ids"):
        evaluate_ranking([9_223_372_036_854_775_808], [1])
    with pytest.raises(ValueError, match="retrieved_ids"):
        evaluate_ranking([1], [9_223_372_036_854_775_808])


def _suite_case(query_id, relevant, retrieved):
    return {"query_id": query_id, "relevant_ids": relevant, "retrieved_ids": retrieved}


def test_suite_evaluation_returns_macro_and_per_query_metrics():
    report = evaluate_ranking_suite(
        [_suite_case("q1", [1], [1]), _suite_case("q2", [2], [99])], k=2
    )
    assert report["query_count"] == 2
    assert report["macro_metrics"]["recall_at_k"] == 0.5
    assert report["macro_metrics"]["ndcg_at_k"] == 0.5
    assert set(report["per_query"]) == {"q1", "q2"}


def test_suite_evaluation_rejects_empty_duplicate_and_malformed_cases():
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_ranking_suite([])
    with pytest.raises(ValueError, match="unique"):
        evaluate_ranking_suite([_suite_case("q", [1], [1]), _suite_case("q", [1], [1])])
    with pytest.raises(ValueError, match="query_id"):
        evaluate_ranking_suite([_suite_case(" ", [1], [1])])


def test_paired_suite_comparison_passes_non_regressing_candidate():
    baseline = [_suite_case("q1", [1], [99]), _suite_case("q2", [2], [2])]
    candidate = [_suite_case("q1", [1], [1]), _suite_case("q2", [2], [2])]
    result = compare_ranking_suites(baseline, candidate, k=2)
    assert result["candidate_passes_evaluation_gate"] is True
    assert result["mean_ndcg_delta"] == 0.5
    assert result["activation"].startswith("not_performed")


def test_paired_suite_comparison_rejects_candidate_with_query_regression():
    baseline = [_suite_case("q1", [1], [1]), _suite_case("q2", [2], [2])]
    candidate = [_suite_case("q1", [1], [99]), _suite_case("q2", [2], [2])]
    result = compare_ranking_suites(baseline, candidate, k=2)
    assert result["candidate_passes_evaluation_gate"] is False
    assert result["worst_query_recall_delta"] == -1.0


def test_paired_suite_comparison_requires_identical_queries_and_labels():
    with pytest.raises(ValueError, match="identical query IDs"):
        compare_ranking_suites([_suite_case("q1", [1], [1])], [_suite_case("q2", [1], [1])])
    with pytest.raises(ValueError, match="relevance labels"):
        compare_ranking_suites([_suite_case("q1", [1], [1])], [_suite_case("q1", [2], [1])])


@pytest.mark.parametrize("threshold", [-1, float("nan"), float("inf"), True, "0.1"])
def test_paired_suite_comparison_rejects_invalid_thresholds(threshold):
    cases = [_suite_case("q1", [1], [1])]
    with pytest.raises(ValueError, match="finite non-negative"):
        compare_ranking_suites(cases, cases, min_mean_ndcg_improvement=threshold)


@pytest.mark.parametrize("bad_ids", [None, 123, {}])
def test_ranking_rejects_non_iterable_id_collections(bad_ids):
    with pytest.raises(ValueError, match="iterable"):
        evaluate_ranking(bad_ids, [1])


def test_suite_evaluation_enforces_a_bounded_case_count():
    cases = [_suite_case(f"q{i}", [i + 1], [i + 1]) for i in range(10001)]
    with pytest.raises(ValueError, match="maximum benchmark suite size"):
        evaluate_ranking_suite(cases)


def test_paired_suite_comparison_rejects_thresholds_that_overflow_float_conversion():
    cases = [_suite_case("q1", [1], [1])]
    with pytest.raises(ValueError, match="finite non-negative"):
        compare_ranking_suites(cases, cases, min_mean_ndcg_improvement=10 ** 10000)


def test_paired_suite_comparison_normalizes_one_shot_relevance_iterables():
    baseline = [_suite_case("q1", iter([1]), [99])]
    candidate = [_suite_case("q1", iter([1]), [1])]
    result = compare_ranking_suites(baseline, candidate, k=2)
    assert result["candidate_passes_evaluation_gate"] is True


def test_ranking_rejects_oversized_id_collections():
    with pytest.raises(ValueError, match="maximum benchmark ID count"):
        evaluate_ranking([1], [1] * 100001)



def test_paired_comparison_enforces_relevance_id_limit_before_materialization():
    relevant_ids = (value for value in range(1, 100_002))
    with pytest.raises(ValueError, match="maximum benchmark ID count"):
        compare_ranking_sets(
            {"q1": relevant_ids},
            {"q1": [1]},
            {"q1": [1]},
        )


def test_paired_comparison_bounds_aggregate_ranking_ids():
    relevant = {f"q-{index}": [1] for index in range(11)}
    baseline = {key: list(range(1, 10_001)) for key in relevant}
    candidate = {key: [1] for key in relevant}
    with pytest.raises(ValueError, match="baseline_ids exceeds the maximum aggregate"):
        compare_ranking_sets(relevant, baseline, candidate)


def test_paired_comparison_bounds_query_count_before_ranking_work():
    relevant = {f"q-{index}": [1] for index in range(1001)}
    rankings = {key: [1] for key in relevant}
    with pytest.raises(ValueError, match="at most 1000 queries"):
        compare_ranking_sets(relevant, rankings, rankings)


def test_paired_comparison_bounds_each_query_ranking_size():
    relevant = {"q1": [1]}
    oversized = {"q1": list(range(1, 10_002))}
    with pytest.raises(ValueError, match=r"maximum benchmark ID count \(10000\)"):
        compare_ranking_sets(relevant, oversized, {"q1": [1]})

def test_suite_evaluation_bounds_each_query_and_aggregate_ids():
    oversized_case = _suite_case("q1", list(range(1, 10_002)), [1])
    with pytest.raises(ValueError, match=r"maximum benchmark ID count \(10000\)"):
        evaluate_ranking_suite([oversized_case])

    cases = [
        _suite_case(f"q{index}", list(range(1, 10_001)), [1])
        for index in range(11)
    ]
    with pytest.raises(ValueError, match="suite relevant_ids exceeds the maximum aggregate"):
        evaluate_ranking_suite(cases)


def test_paired_suite_comparison_bounds_aggregate_ids():
    baseline = [
        _suite_case(f"q{index}", [1], list(range(1, 10_001)))
        for index in range(11)
    ]
    candidate = [
        _suite_case(f"q{index}", [1], [1])
        for index in range(11)
    ]
    with pytest.raises(ValueError, match="suite retrieved_ids exceeds the maximum aggregate"):
        compare_ranking_suites(baseline, candidate)



def test_ranking_rejects_unordered_retrieved_ids():
    with pytest.raises(ValueError, match="ordered sequence"):
        evaluate_ranking([1], {1, 2})


def test_paired_comparison_rejects_unordered_rankings():
    with pytest.raises(ValueError, match="ordered sequence"):
        compare_ranking_sets(
            {"q1": [1]},
            {"q1": {1, 2}},
            {"q1": [1, 2]},
        )
    with pytest.raises(ValueError, match="ordered sequence"):
        compare_ranking_sets(
            {"q1": [1]},
            {"q1": [1, 2]},
            {"q1": {1, 2}},
        )


def test_suite_evaluation_rejects_unordered_retrieved_ids():
    with pytest.raises(ValueError, match="ordered sequence"):
        evaluate_ranking_suite([_suite_case("q1", [1], {1, 2})])


def test_paired_suite_comparison_rejects_unordered_retrieved_ids():
    with pytest.raises(ValueError, match="ordered sequence"):
        compare_ranking_suites(
            [_suite_case("q1", [1], {1, 2})],
            [_suite_case("q1", [1], [1, 2])],
        )
