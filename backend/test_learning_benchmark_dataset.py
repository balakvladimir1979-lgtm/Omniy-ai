import copy

import pytest

from learning_benchmark_dataset import load_benchmark_dataset


def valid_dataset():
    return {
        "schema_version": 1,
        "dataset_id": "curated-russian-retrieval-v1",
        "cases": [
            {
                "query_id": "coin-identification",
                "query": "Определи монету по описанию и клейму",
                "relevant_ids": [8, 3],
                "annotation_basis": "Ручная проверка карточек каталога по совпадающим признакам",
            },
            {
                "query_id": "memory-recall",
                "query": "Что было решено о проверке фактов?",
                "relevant_ids": [12],
                "annotation_basis": "Сверено с утверждённой записью памяти",
            },
        ],
    }


def test_dataset_is_normalized_and_fingerprint_is_stable():
    source = valid_dataset()
    loaded = load_benchmark_dataset(source)
    reordered = copy.deepcopy(source)
    reordered["cases"].reverse()
    reordered["cases"][0]["relevant_ids"].reverse()

    assert loaded["cases"][0]["query_id"] == "coin-identification"
    assert loaded["cases"][0]["relevant_ids"] == [3, 8]
    assert loaded["fingerprint"] == load_benchmark_dataset(reordered)["fingerprint"]
    assert len(loaded["fingerprint"]) == 64


def test_dataset_fingerprint_changes_when_label_changes():
    source = valid_dataset()
    original = load_benchmark_dataset(source)["fingerprint"]
    source["cases"][0]["relevant_ids"] = [3, 9]
    assert load_benchmark_dataset(source)["fingerprint"] != original


@pytest.mark.parametrize("payload", [None, [], "dataset", 1])
def test_dataset_requires_json_object(payload):
    with pytest.raises(ValueError, match="JSON object"):
        load_benchmark_dataset(payload)


def test_dataset_rejects_unknown_or_missing_top_level_fields():
    source = valid_dataset()
    source["owner"] = "unexpected"
    with pytest.raises(ValueError, match="exactly"):
        load_benchmark_dataset(source)


@pytest.mark.parametrize("schema_version", [0, 2, True, "1"])
def test_dataset_rejects_unsupported_schema_versions(schema_version):
    source = valid_dataset()
    source["schema_version"] = schema_version
    with pytest.raises(ValueError, match="schema_version"):
        load_benchmark_dataset(source)


def test_dataset_requires_at_least_one_case():
    source = valid_dataset()
    source["cases"] = []
    with pytest.raises(ValueError, match="non-empty list"):
        load_benchmark_dataset(source)


@pytest.mark.parametrize("bad_id", ["", " ", None, 123])
def test_dataset_rejects_invalid_query_ids(bad_id):
    source = valid_dataset()
    source["cases"][0]["query_id"] = bad_id
    with pytest.raises(ValueError, match="query_id"):
        load_benchmark_dataset(source)


def test_dataset_rejects_duplicate_query_ids():
    source = valid_dataset()
    source["cases"][1]["query_id"] = source["cases"][0]["query_id"]
    with pytest.raises(ValueError, match="duplicate query_id"):
        load_benchmark_dataset(source)


@pytest.mark.parametrize("bad_query", ["", "  ", None, 12])
def test_dataset_rejects_empty_or_non_text_queries(bad_query):
    source = valid_dataset()
    source["cases"][0]["query"] = bad_query
    with pytest.raises(ValueError, match="query must"):
        load_benchmark_dataset(source)


@pytest.mark.parametrize("bad_ids", [[], None, "3", [0], [-1], [True], [1.5], [1, 1]])
def test_dataset_rejects_invalid_relevance_labels(bad_ids):
    source = valid_dataset()
    source["cases"][0]["relevant_ids"] = bad_ids
    with pytest.raises(ValueError, match="relevant_ids|duplicate relevant"):
        load_benchmark_dataset(source)


@pytest.mark.parametrize("basis", ["", " ", None, 1])
def test_dataset_requires_annotation_provenance(basis):
    source = valid_dataset()
    source["cases"][0]["annotation_basis"] = basis
    with pytest.raises(ValueError, match="annotation_basis"):
        load_benchmark_dataset(source)


def test_dataset_rejects_extra_case_fields():
    source = valid_dataset()
    source["cases"][0]["unreviewed"] = True
    with pytest.raises(ValueError, match="exactly query_id"):
        load_benchmark_dataset(source)


def test_dataset_trims_identifiers_and_provenance():
    source = valid_dataset()
    source["dataset_id"] = " curated-set "
    source["cases"][0]["query_id"] = " coin-identification "
    source["cases"][0]["annotation_basis"] = " manual review "
    loaded = load_benchmark_dataset(source)
    assert loaded["dataset_id"] == "curated-set"
    assert loaded["cases"][0]["query_id"] == "coin-identification"
    assert loaded["cases"][0]["annotation_basis"] == "manual review"


def test_dataset_rejects_query_ids_that_collide_after_trimming():
    source = valid_dataset()
    source["cases"][0]["query_id"] = "duplicate-query"
    source["cases"][1]["query_id"] = " duplicate-query "
    with pytest.raises(ValueError, match="duplicate query_id after normalization"):
        load_benchmark_dataset(source)


def test_dataset_rejects_relevant_ids_outside_postgres_bigint_range():
    source = valid_dataset()
    source["cases"][0]["relevant_ids"] = [9_223_372_036_854_775_808]
    with pytest.raises(ValueError, match="positive integer IDs"):
        load_benchmark_dataset(source)


def test_dataset_enforces_per_case_relevant_id_limit():
    source = valid_dataset()
    source["cases"][0]["relevant_ids"] = list(range(1, 10_002))
    with pytest.raises(ValueError, match="cannot contain more than 10000 relevant IDs"):
        load_benchmark_dataset(source)


def test_dataset_enforces_total_relevant_id_limit():
    source = valid_dataset()
    source["cases"] = [
        {
            "query_id": f"query-{index}",
            "query": f"Curated query {index}",
            "relevant_ids": list(range(1, 10_001)),
            "annotation_basis": "Reviewed by a curator",
        }
        for index in range(11)
    ]
    with pytest.raises(ValueError, match="more than 100000 relevant IDs in total"):
        load_benchmark_dataset(source)
