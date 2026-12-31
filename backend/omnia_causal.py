"""Deterministic structural validation for explicitly supplied causal DAGs.

This module validates graph topology only. It does not infer causal edges from data
or estimate real-world intervention effects.
"""
from __future__ import annotations

import re
from collections import deque
from typing import Any


class CausalGraphError(ValueError):
    """Raised when a supplied causal graph is malformed or cyclic."""


_NODE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_MAX_NODES = 64
_MAX_EDGES = 256


def validate_causal_graph(
    nodes: list[str],
    edges: list[tuple[str, str]],
    source: str,
    outcome: str,
) -> dict[str, Any]:
    """Validate a directed acyclic graph and inspect reachability.

    An edge (A, B) means the caller asserts A -> B. The function checks structure,
    not whether that asserted causal relationship is true.
    """
    if not isinstance(nodes, list) or not 1 <= len(nodes) <= _MAX_NODES:
        raise CausalGraphError(f"Nodes must contain 1 to {_MAX_NODES} identifiers")
    if not isinstance(edges, list) or len(edges) > _MAX_EDGES:
        raise CausalGraphError(f"Edges must contain at most {_MAX_EDGES} pairs")
    if any(not isinstance(node, str) or not _NODE_RE.fullmatch(node) for node in nodes):
        raise CausalGraphError("Node identifiers must use ASCII letters, digits, and underscores")
    if len(set(nodes)) != len(nodes):
        raise CausalGraphError("Node identifiers must be unique")
    node_set = set(nodes)
    if (
        not isinstance(source, str)
        or not isinstance(outcome, str)
        or source not in node_set
        or outcome not in node_set
    ):
        raise CausalGraphError("Source and outcome must both be declared node identifiers")

    adjacency: dict[str, list[str]] = {node: [] for node in nodes}
    reverse: dict[str, list[str]] = {node: [] for node in nodes}
    seen_edges: set[tuple[str, str]] = set()
    for edge in edges:
        if not isinstance(edge, (tuple, list)) or len(edge) != 2:
            raise CausalGraphError("Every edge must be a two-item [cause, effect] pair")
        cause, effect = edge
        if not isinstance(cause, str) or not isinstance(effect, str):
            raise CausalGraphError("Every edge endpoint must be a string node identifier")
        if cause not in node_set or effect not in node_set:
            raise CausalGraphError("Every edge endpoint must be declared in nodes")
        if cause == effect:
            raise CausalGraphError("Self-causation is not allowed in a DAG")
        pair = (cause, effect)
        if pair in seen_edges:
            raise CausalGraphError("Duplicate edges are not allowed")
        seen_edges.add(pair)
        adjacency[cause].append(effect)
        reverse[effect].append(cause)

    for values in adjacency.values():
        values.sort()
    for values in reverse.values():
        values.sort()

    indegree = {node: len(reverse[node]) for node in nodes}
    ready = deque(sorted(node for node, degree in indegree.items() if degree == 0))
    topological: list[str] = []
    while ready:
        node = ready.popleft()
        topological.append(node)
        for child in adjacency[node]:
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    if len(topological) != len(nodes):
        # Kahn's residual set also contains acyclic nodes downstream of a cycle.
        # Find one concrete cycle instead of incorrectly labeling every residual
        # node as a cycle participant.
        residual = {node for node, degree in indegree.items() if degree > 0}
        color = {node: 0 for node in residual}
        stack: list[str] = []
        stack_positions: dict[str, int] = {}
        cycle_witness: list[str] | None = None

        def find_cycle(node: str) -> bool:
            nonlocal cycle_witness
            color[node] = 1
            stack_positions[node] = len(stack)
            stack.append(node)
            for child in adjacency[node]:
                if child not in residual:
                    continue
                if color[child] == 0:
                    if find_cycle(child):
                        return True
                elif color[child] == 1:
                    cycle_witness = stack[stack_positions[child]:] + [child]
                    return True
            stack.pop()
            stack_positions.pop(node, None)
            color[node] = 2
            return False

        for node in sorted(residual):
            if color[node] == 0 and find_cycle(node):
                break
        if cycle_witness is None:
            raise CausalGraphError("Causal cycle detected; cycle witness unavailable")
        raise CausalGraphError("Causal cycle detected: " + " -> ".join(cycle_witness))

    def reachable(start: str, graph: dict[str, list[str]]) -> set[str]:
        found: set[str] = set()
        queue = deque([start])
        while queue:
            current = queue.popleft()
            for neighbor in graph[current]:
                if neighbor not in found and neighbor != start:
                    found.add(neighbor)
                    queue.append(neighbor)
        return found

    descendants = reachable(source, adjacency)
    ancestors = reachable(outcome, reverse)
    path: list[str] | None = None
    if source != outcome and outcome in descendants:
        queue = deque([(source, [source])])
        visited = {source}
        while queue and path is None:
            current, route = queue.popleft()
            for child in adjacency[current]:
                if child == outcome:
                    path = route + [child]
                    break
                if child not in visited:
                    visited.add(child)
                    queue.append((child, route + [child]))

    return {
        "status": "valid_dag",
        "acyclic": True,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "topological_order": topological,
        "source": source,
        "outcome": outcome,
        "directed_path_exists": path is not None,
        "one_directed_path": path,
        "descendants_of_source": sorted(descendants),
        "ancestors_of_outcome": sorted(ancestors),
        "scope": "graph_structure_only_causal_edges_are_user_assumptions_no_effect_estimation",
    }

def check_d_separation(
    nodes: list[str],
    edges: list[tuple[str, str]],
    sources: list[str],
    outcomes: list[str],
    conditioned: list[str] | None = None,
) -> dict[str, Any]:
    """Check d-separation using ancestral moralization of a supplied causal DAG.

    This is a graph-theoretic conditional-independence test only. It does not
    validate whether the supplied causal edges are true in the real world.
    """
    if not isinstance(nodes, list) or not nodes:
        raise CausalGraphError("Nodes must contain at least one declared identifier")
    # Reuse the canonical DAG validator so malformed edges and cycles fail closed.
    validate_causal_graph(nodes, edges, nodes[0], nodes[0])
    node_set = set(nodes)

    def validate_group(values: object, label: str, *, allow_empty: bool = False) -> list[str]:
        if not isinstance(values, list) or (not allow_empty and not values):
            qualifier = "a list" if allow_empty else "a non-empty list"
            raise CausalGraphError(f"{label} must be {qualifier}")
        # Each group is a subset of the declared graph nodes. Enforce the same
        # hard bound before iterating or building sets from untrusted input.
        if len(values) > _MAX_NODES:
            raise CausalGraphError(
                f"{label} cannot exceed the {_MAX_NODES}-node graph limit"
            )
        if any(not isinstance(value, str) or value not in node_set for value in values):
            raise CausalGraphError(f"Every {label} entry must be a declared node")
        if len(set(values)) != len(values):
            raise CausalGraphError(f"{label} entries must be unique")
        return values

    source_nodes = validate_group(sources, "sources")
    outcome_nodes = validate_group(outcomes, "outcomes")
    conditioned_nodes = validate_group(
        [] if conditioned is None else conditioned,
        "conditioned",
        allow_empty=True,
    )
    if set(source_nodes) & set(outcome_nodes):
        raise CausalGraphError("Sources and outcomes must be disjoint node groups")
    if set(conditioned_nodes) & (set(source_nodes) | set(outcome_nodes)):
        raise CausalGraphError("Conditioned nodes must not overlap sources or outcomes")

    parents: dict[str, set[str]] = {node: set() for node in nodes}
    children: dict[str, set[str]] = {node: set() for node in nodes}
    for cause, effect in edges:
        parents[effect].add(cause)
        children[cause].add(effect)

    # Only ancestors of X, Y, and Z can participate in the relevant paths.
    ancestors = set(source_nodes) | set(outcome_nodes) | set(conditioned_nodes)
    frontier = list(ancestors)
    while frontier:
        current = frontier.pop()
        for parent in parents[current]:
            if parent not in ancestors:
                ancestors.add(parent)
                frontier.append(parent)

    # Moralize the ancestral subgraph: connect parents to children and marry
    # every pair of parents of the same child (which opens conditioned colliders).
    undirected: dict[str, set[str]] = {node: set() for node in ancestors}
    for child in ancestors:
        child_parents = sorted(parents[child] & ancestors)
        for parent in child_parents:
            undirected[parent].add(child)
            undirected[child].add(parent)
        for index, left in enumerate(child_parents):
            for right in child_parents[index + 1:]:
                undirected[left].add(right)
                undirected[right].add(left)

    blocked = set(conditioned_nodes)
    starts = sorted(set(source_nodes) - blocked)
    targets = set(outcome_nodes) - blocked
    queue = deque((node, [node]) for node in starts)
    visited = set(starts)
    connecting_path: list[str] | None = None
    while queue:
        current, path = queue.popleft()
        if current in targets:
            connecting_path = path
            break
        for neighbor in sorted(undirected[current] - blocked):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, path + [neighbor]))

    separated = connecting_path is None
    return {
        "status": "d_separated" if separated else "not_d_separated",
        "d_separated": separated,
        "sources": sorted(source_nodes),
        "outcomes": sorted(outcome_nodes),
        "conditioned": sorted(conditioned_nodes),
        "ancestral_node_count": len(ancestors),
        "connecting_moral_path": connecting_path,
        "scope": "graphical_conditional_independence_only_edges_are_user_assumptions_not_real_world_causal_evidence",
    }

