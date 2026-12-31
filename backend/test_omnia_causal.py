import pytest

from omnia_causal import CausalGraphError, check_d_separation, validate_causal_graph


def test_valid_graph_returns_path_and_structural_scope():
    result = validate_causal_graph(
        ["A", "B", "C", "D"],
        [("A", "B"), ("B", "C"), ("A", "D")],
        "A",
        "C",
    )

    assert result["status"] == "valid_dag"
    assert result["acyclic"] is True
    assert result["directed_path_exists"] is True
    assert result["one_directed_path"] == ["A", "B", "C"]
    assert result["descendants_of_source"] == ["B", "C", "D"]
    assert result["ancestors_of_outcome"] == ["A", "B"]
    assert result["scope"] == "graph_structure_only_causal_edges_are_user_assumptions_no_effect_estimation"


def test_disconnected_outcome_has_no_directed_path():
    result = validate_causal_graph(["A", "B", "C"], [("A", "B")], "A", "C")

    assert result["directed_path_exists"] is False
    assert result["one_directed_path"] is None
    assert result["descendants_of_source"] == ["B"]
    assert result["ancestors_of_outcome"] == []


def test_empty_edge_list_is_a_valid_dag():
    result = validate_causal_graph(["A"], [], "A", "A")

    assert result["acyclic"] is True
    assert result["edge_count"] == 0
    assert result["directed_path_exists"] is False


def test_cycle_witness_excludes_downstream_residual_nodes():
    with pytest.raises(CausalGraphError, match=r"Causal cycle detected: A -> B -> A"):
        validate_causal_graph(
            ["A", "B", "C", "D"],
            [("A", "B"), ("B", "A"), ("B", "C")],
            "A",
            "D",
        )


def test_cycle_witness_is_deterministic():
    graph = (["A", "B", "C"], [("B", "C"), ("A", "B"), ("C", "A")])
    messages = []
    for _ in range(3):
        with pytest.raises(CausalGraphError) as error:
            validate_causal_graph(*graph, "A", "C")
        messages.append(str(error.value))

    assert messages == ["Causal cycle detected: A -> B -> C -> A"] * 3


@pytest.mark.parametrize(
    "nodes, edges, source, outcome",
    [
        ([], [], "A", "A"),
        ([f"N{i}" for i in range(65)], [], "N0", "N1"),
        (["A", "A"], [], "A", "A"),
        (["bad-node"], [], "bad-node", "bad-node"),
        (["A"], [("A", "missing")], "A", "A"),
        (["A"], [("A", "A")], "A", "A"),
        (["A", "B"], [("A", "B"), ("A", "B")], "A", "B"),
        (["A", "B"], [("A",)], "A", "B"),
        (["A", "B"], [("A", 1)], "A", "B"),
        (["A", "B"], [], "missing", "B"),
        (["A", "B"], [], "A", "missing"),
        (["A", "B"], [("A", "B")] * 257, "A", "B"),
    ],
)
def test_malformed_graphs_fail_closed(nodes, edges, source, outcome):
    with pytest.raises(CausalGraphError):
        validate_causal_graph(nodes, edges, source, outcome)


def test_node_and_edge_limits_accept_their_exact_boundaries():
    nodes = [f"N{i}" for i in range(64)]
    edges = [(f"N{i}", f"N{i + 1}") for i in range(63)]
    result = validate_causal_graph(nodes, edges, "N0", "N63")

    assert result["node_count"] == 64
    assert result["edge_count"] == 63
    assert result["directed_path_exists"] is True


def test_topological_order_contains_every_node_once():
    nodes = ["A", "B", "C", "D", "E"]
    edges = [("A", "C"), ("B", "C"), ("C", "D")]

    result = validate_causal_graph(nodes, edges, "A", "D")
    positions = {node: index for index, node in enumerate(result["topological_order"])}

    assert set(result["topological_order"]) == set(nodes)
    assert len(positions) == len(nodes)
    assert all(positions[cause] < positions[effect] for cause, effect in edges)


def test_exact_maximum_edge_count_is_accepted():
    nodes = [f"N{i}" for i in range(24)]
    edges = [
        (nodes[left], nodes[right])
        for left in range(len(nodes))
        for right in range(left + 1, len(nodes))
    ][:256]

    result = validate_causal_graph(nodes, edges, "N0", "N23")

    assert result["edge_count"] == 256
    assert result["directed_path_exists"] is True

def test_d_separation_blocks_a_chain_when_middle_node_is_conditioned():
    nodes = ["A", "B", "C"]
    edges = [("A", "B"), ("B", "C")]

    open_path = check_d_separation(nodes, edges, ["A"], ["C"])
    blocked_path = check_d_separation(nodes, edges, ["A"], ["C"], ["B"])

    assert open_path["status"] == "not_d_separated"
    assert open_path["connecting_moral_path"] == ["A", "B", "C"]
    assert blocked_path["status"] == "d_separated"
    assert blocked_path["connecting_moral_path"] is None


def test_d_separation_detects_collider_and_conditioning_that_opens_it():
    nodes = ["A", "B", "C"]
    edges = [("A", "C"), ("B", "C")]

    unconditioned = check_d_separation(nodes, edges, ["A"], ["B"])
    conditioned_on_collider = check_d_separation(nodes, edges, ["A"], ["B"], ["C"])

    assert unconditioned["d_separated"] is True
    assert conditioned_on_collider["d_separated"] is False
    assert conditioned_on_collider["connecting_moral_path"] == ["A", "B"]


def test_conditioning_on_descendant_of_collider_opens_the_path():
    nodes = ["A", "B", "C", "D"]
    edges = [("A", "C"), ("B", "C"), ("C", "D")]

    result = check_d_separation(nodes, edges, ["A"], ["B"], ["D"])

    assert result["status"] == "not_d_separated"
    assert result["connecting_moral_path"] == ["A", "B"]


def test_d_separation_supports_multiple_sources_and_outcomes_deterministically():
    nodes = ["A", "B", "C", "D", "E"]
    edges = [("A", "C"), ("B", "C"), ("C", "D"), ("C", "E")]

    results = [
        check_d_separation(nodes, edges, ["B", "A"], ["E", "D"]),
        check_d_separation(nodes, edges, ["A", "B"], ["D", "E"]),
    ]

    assert results[0] == results[1]
    assert results[0]["status"] == "not_d_separated"
    assert results[0]["sources"] == ["A", "B"]
    assert results[0]["outcomes"] == ["D", "E"]


@pytest.mark.parametrize(
    "sources, outcomes, conditioned",
    [
        ([], ["B"], []),
        (["A"], [], []),
        (["missing"], ["B"], []),
        (["A"], ["B"], ["missing"]),
        (["A", "A"], ["B"], []),
        (["A"], ["B", "B"], []),
        (["A", "B"], ["B", "C"], []),
        (["A"], ["B"], ["A"]),
        (["A"], ["B"], ["B"]),
        (["A"], ["B"], ["A", "B"]),
        (["A"], ["B"], "C"),
    ],
)
def test_d_separation_rejects_invalid_node_groups(sources, outcomes, conditioned):
    with pytest.raises(CausalGraphError):
        check_d_separation(["A", "B", "C"], [("A", "C")], sources, outcomes, conditioned)


def test_d_separation_rejects_cyclic_graphs():
    with pytest.raises(CausalGraphError, match="Causal cycle detected"):
        check_d_separation(
            ["A", "B", "C"],
            [("A", "B"), ("B", "C"), ("C", "A")],
            ["A"],
            ["C"],
        )


def test_d_separation_reports_its_limited_graphical_scope():
    result = check_d_separation(["A", "B"], [("A", "B")], ["A"], ["B"])

    assert result["scope"] == (
        "graphical_conditional_independence_only_edges_are_user_assumptions_not_real_world_causal_evidence"
    )



@pytest.mark.parametrize("group_name", ["sources", "outcomes", "conditioned"])
def test_d_separation_rejects_groups_larger_than_the_graph_node_limit(group_name):
    nodes = [f"N{i}" for i in range(64)]
    oversized_group = ["N0"] * 65
    groups = {
        "sources": (oversized_group, ["N1"], []),
        "outcomes": (["N0"], oversized_group, []),
        "conditioned": (["N0"], ["N1"], oversized_group),
    }

    with pytest.raises(CausalGraphError, match="cannot exceed the 64-node graph limit"):
        check_d_separation(nodes, [], *groups[group_name])
