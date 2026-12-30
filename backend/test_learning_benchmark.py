import pytest

from learning_benchmark import evaluate_ranking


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


def _case(query_id, relevant, retrieved):
    return {
        "query_id": query_id,
        "relevant_ids": relevant,
        "retrieved_ids": retrieved,
    }


def test_suite_evaluation_returns_macro_and_per_query_metrics():
    report = evaluate_ranking_suite(
        [_case("q1", [1], [1]), _case("q2", [2], [99])], k=2
    )
    assert report["query_count"] == 2
    assert report["macro_metrics"]["recall_at_k"] == 0.5
    assert report["macro_metrics"]["ndcg_at_k"] == 0.5
    assert set(report["per_query"]) == {"q1", "q2"}


def test_suite_evaluation_rejects_empty_duplicate_and_malformed_cases():
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_ranking_suite([])
    with pytest.raises(ValueError, match="unique"):
        evaluate_ranking_suite([_case("q", [1], [1]), _case("q", [1], [1])])
    with pytest.raises(ValueError, match="query_id"):
        evaluate_ranking_suite([_case(" ", [1], [1])])


def test_paired_suite_comparison_passes_non_regressing_candidate():
    baseline = [_case("q1", [1], [99]), _case("q2", [2], [2])]
    candidate = [_case("q1", [1], [1]), _case("q2", [2], [2])]
    result = compare_ranking_suites(baseline, candidate, k=2)
    assert result["candidate_passes_evaluation_gate"] is True
    assert result["mean_ndcg_delta"] == 0.5
    assert result["activation"].startswith("not_performed")


def test_paired_suite_comparison_rejects_candidate_with_query_regression():
    baseline = [_case("q1", [1], [1]), _case("q2", [2], [2])]
    candidate = [_case("q1", [1], [99]), _case("q2", [2], [2])]
    result = compare_ranking_suites(baseline, candidate, k=2)
    assert result["candidate_passes_evaluation_gate"] is False
    assert result["worst_query_recall_delta"] == -1.0


def test_paired_suite_comparison_requires_identical_queries_and_labels():
    with pytest.raises(ValueError, match="identical query IDs"):
        compare_ranking_suites([_case("q1", [1], [1])], [_case("q2", [1], [1])])
    with pytest.raises(ValueError, match="relevance labels"):
        compare_ranking_suites([_case("q1", [1], [1])], [_case("q1", [2], [1])])


@pytest.mark.parametrize(
    "threshold",
    [-1, float("nan"), float("inf"), True, "0.1"],
)
def test_paired_suite_comparison_rejects_invalid_thresholds(threshold):
    cases = [_case("q1", [1], [1])]
    with pytest.raises(ValueError, match="finite non-negative"):
        compare_ranking_suites(
            cases, cases, min_mean_ndcg_improvement=threshold
        )


@pytest.mark.parametrize("bad_ids", [None, 123, {}])
def test_ranking_rejects_non_iterable_id_collections(bad_ids):
    with pytest.raises(ValueError, match="iterable"):
        evaluate_ranking(bad_ids, [1])


def test_suite_evaluation_enforces_a_bounded_case_count():
    cases = [_case(f"q{i}", [i + 1], [i + 1]) for i in range(10001)]
    with pytest.raises(ValueError, match="maximum benchmark suite size"):
        evaluate_ranking_suite(cases)
