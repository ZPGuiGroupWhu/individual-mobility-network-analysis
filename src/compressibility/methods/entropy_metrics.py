"""Random-walk entropy and mean entropy reduction, both in bits per step."""

from __future__ import annotations

import networkx as nx

from src.compressibility.methods.rate_distortion import (
    mean_entropy_reduction,
    rate_distortion,
)


def _component_metrics(G, weight=None):
    """Compute mean entropy reduction and entropy rate for a connected component."""
    A = nx.to_numpy_array(G, weight=weight)
    rd_upper, _, _, _ = rate_distortion(A)
    return {
        "mean_entropy_reduction": mean_entropy_reduction(rd_upper),
        "random_walk_entropy": rd_upper[-1],
    }


def graph_rate_distortion_metrics(G, weight=None, mode="weighted"):
    """
    Compute mean entropy reduction and random-walk entropy rate.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        Input graph.
    weight : str or None
        Edge attribute used as weight when constructing the adjacency matrix.
    mode : {"weighted", "gcc", "all"}
        Component handling policy. ``weighted`` averages component metrics by
        node count, ``gcc`` uses the largest connected component, and ``all``
        computes metrics on the graph as supplied.

    Returns
    -------
    dict
        Dictionary with ``mean_entropy_reduction`` and ``random_walk_entropy``.
    """
    if G.number_of_nodes() < 2:
        return {
            "mean_entropy_reduction": 0.0,
            "random_walk_entropy": 0.0,
        }

    if G.is_directed():
        components = list(nx.strongly_connected_components(G))
    else:
        components = list(nx.connected_components(G))

    if mode == "all":
        return _component_metrics(G, weight=weight)

    if mode == "gcc":
        gcc_nodes = max(components, key=len)
        return _component_metrics(G.subgraph(gcc_nodes), weight=weight)

    if mode == "weighted":
        total_nodes = G.number_of_nodes()
        reduction = 0.0
        random_walk_entropy = 0.0

        for comp in components:
            subG = G.subgraph(comp)

            if subG.number_of_nodes() < 2:
                continue

            metrics = _component_metrics(subG, weight=weight)
            node_fraction = subG.number_of_nodes() / total_nodes
            reduction += metrics["mean_entropy_reduction"] * node_fraction
            random_walk_entropy += metrics["random_walk_entropy"] * node_fraction

        return {
            "mean_entropy_reduction": reduction,
            "random_walk_entropy": random_walk_entropy,
        }

    raise ValueError(
        f"Unknown mode: {mode}. "
        "Choose from {'weighted', 'gcc', 'all'}."
    )
