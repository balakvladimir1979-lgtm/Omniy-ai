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
