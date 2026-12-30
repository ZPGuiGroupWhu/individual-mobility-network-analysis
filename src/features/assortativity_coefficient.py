"""Global endpoint correlations; pair iterators adapted from NetworkX (see notices)."""

import networkx as nx
from scipy.stats import pearsonr


def node_degree_xyw(G, x="out", y="in", edge_weight=None):
    """
    An iterator that returns the degree-degree pairs of the corresponding nodes of all edges in G, and the weights of the edges.
    :param G: NetworkX graph
    :param x: The degree type for source node (directed graphs only).
    :param y: The degree type for target node (directed graphs only).
    :param edge_weight: The edge attribute key. if edge_weight=None, no weights are returned.
    :return: Generates 3-tuple of (degree, degree, weight) values.

    note:
    For undirected graphs each edge is produced twice, once for each edge representation (u, v) and (v, u), with the exception of self-loop edges which only appear once.

    """
    if G.is_directed():
        direction = {"out": G.out_degree, "in": G.in_degree}
        xdeg = direction[x]
        ydeg = direction[y]
    else:
        xdeg = ydeg = G.degree

    for u, nbrsdict in G.adjacency():
        uattr = xdeg[u]
        if G.is_multigraph():
            for v, keys in nbrsdict.items():
                vattr = ydeg[v]
                for _, vals in keys.items():
                    if edge_weight is None:
                        yield (uattr, vattr)
                    else:
                        ewgt = vals.get(edge_weight, None)
                        yield (uattr, vattr, ewgt)
        else:
            for v, vals in nbrsdict.items():
                vattr = ydeg[v]
                if edge_weight is None:
                    yield (uattr, vattr)
                else:
                    ewgt = vals.get(edge_weight, None)
                    yield (uattr, vattr, ewgt)


def node_attribute_xyw(G, attribute, edge_weight=None):
    """
    An iterator that returns the attribute-attribute pairs of the corresponding nodes of all edges in G, and the weights of the edges.
    :param G: NetworkX graph
    :param attribute: The node attribute key.
    :param edge_weight: The edge attribute key. if edge_weight=None, no weights are returned.
    :return:
    (x, y, weight): 3-tuple
    Generates 3-tuple of (attribute, attribute, weight) values.

    note:
    For undirected graphs each edge is produced twice, once for each edge representation (u, v) and (v, u), with the exception of self-loop edges which only appear once.
    refer:
    https://networkx.org/documentation/stable/_modules/networkx/algorithms/assortativity/pairs.html#node_attribute_xy
    """
    if edge_weight is None:
        # Same ordered endpoint pairs as the former local iterator (NetworkX 3.3).
        yield from nx.node_attribute_xy(G, attribute)
        return
    for u, neighbors in G.adjacency():
        for v, edge in neighbors.items():
            records = edge.values() if G.is_multigraph() else (edge,)
            for data in records:
                yield G.nodes[u].get(attribute), G.nodes[v].get(attribute), data.get(edge_weight)


def assortativity_coefficient(G, attribute, x='in', y='out', alternative='two-sided', edge_weight=None):
    """Return Pearson's r and p-value for the attributes at both ends of each edge.

    For degree assortativity, x and y select the endpoint degree types on directed
    graphs. An integer edge weight repeats each endpoint pair that many times.
    Constant inputs give NaN.
    """
    if attribute == "degree":
        xyw = list(node_degree_xyw(G, x, y, edge_weight=edge_weight))
    else:
        xyw = list(node_attribute_xyw(G, attribute, edge_weight=edge_weight))

    # if edge_weight is not None, extend data according to weight.
    if edge_weight is not None:
        xyw_weighted = []
        for x, y, w in xyw:
            if not isinstance(w, int):
                raise ValueError(f"edge weight {w} is not an integer")
            xyw_weighted.extend([(x, y)] * w)
    else:
        xyw_weighted = xyw

    x, y = zip(*xyw_weighted)
    return pearsonr(x, y, alternative=alternative)
