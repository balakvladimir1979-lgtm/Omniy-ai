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
