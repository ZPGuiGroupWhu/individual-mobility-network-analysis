"""Topological feature extraction for individual mobility networks.

Inputs are NetworkX node-link JSON files named ``G_*.json``. The main output is
``topological_stats.csv``, with one row per individual network and columns used
by downstream feature processing and dispersion summaries.
"""

from multiprocessing import Pool
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import powerlaw

from src.utils.io import read_graph
from src.features.assortativity_coefficient import assortativity_coefficient


def fitting_parameters(sequence, xmin=None, discrete=False):
    """Select a family by signs of pairwise log likelihood ratios.

    Parameter 1 is the manuscript gamma only for a truncated power law.
    Comparison p-values are not goodness-of-fit tests. Ties without a
    winner return missing fields.
    """
    fit = powerlaw.Fit(sequence, xmin=xmin, discrete=discrete, verbose=False)
    ratio1, p1 = fit.distribution_compare('exponential', 'power_law')
    ratio2, p2 = fit.distribution_compare('exponential', 'truncated_power_law')
    ratio3, p3 = fit.distribution_compare('power_law', 'truncated_power_law')
    if ratio1 > 0 and ratio2 > 0:
        return 'Exponential', p1, p2, fit.exponential.parameter1, None, None

    elif ratio1 < 0 and ratio3 > 0:
        return 'Power Law', p1, p3, fit.power_law.alpha, None, fit.power_law.xmin

    elif ratio2 < 0 and ratio3 < 0:
        return 'Truncated Power Law', p2, p3, fit.truncated_power_law.alpha, fit.truncated_power_law.parameter2, fit.truncated_power_law.xmin

    else:
        return None, None, None, None, None, None


def edge_and_node_counts(G):
    E = G.number_of_edges()
    N = G.number_of_nodes()
    return E, N


def average_degree(G):
    E = G.number_of_edges()
    N = G.number_of_nodes()
    return (2 * E) / N


def degree_sequence(G):
    return list(dict(G.degree()).values())


def fitting_degree_sequence(G):
    degree_seq = degree_sequence(G)
    try:
        return fitting_parameters(degree_seq, discrete=True)
    except (ValueError, TypeError, ZeroDivisionError) as e:
        print(f"Undefined distribution fit: {e}")
        return None, None, None, None, None, None


def degree_fraction_sequence(G):
    degrees = degree_sequence(G)
    total = sum(degrees)
    return [int(degree) / total for degree in degrees]


def fitting_degree_fraction_sequence(G):
    degree_fraction_seq = degree_fraction_sequence(G)
    try:
        return fitting_parameters(degree_fraction_seq)
    except (ValueError, TypeError, ZeroDivisionError) as e:
        print(f"Undefined distribution fit: {e}")
        return None, None, None, None, None, None


def average_shortest_path_length(G, normalize=False):
    """Unweighted hops; disconnected inputs use only the largest component."""
    if nx.is_connected(G):
        avg_p = nx.average_shortest_path_length(G)
    else:
        print('Disconnected IMN; compute the average shortest path for the largest component.')
        max_connected_component = max(nx.connected_components(G), key=len)
        subgraph = G.subgraph(max_connected_component)
        avg_p = nx.average_shortest_path_length(subgraph)

    if normalize:
        avg_p = avg_p / np.log(G.number_of_nodes())
    return avg_p


def average_clustering_coefficient(G):
    return nx.average_clustering(G)


def attribute_assortativities(G, alternative='two-sided'):
    """Return r and p for degree, visits, then the separate weighted diagnostic."""
    degree = assortativity_coefficient(
        G, attribute='degree', alternative=alternative, edge_weight=None)
    visits = assortativity_coefficient(
        G, attribute='visit_count', alternative=alternative, edge_weight=None)
    weighted = assortativity_coefficient(
        G, attribute='visit_count', alternative=alternative, edge_weight='movement_count')
    return (*degree, *visits, *weighted)


def topological_features_individual(G_name):
    """One record per IMN; assortativities use both orientations per edge."""
    graph = read_graph(G_name)
    edges, nodes = edge_and_node_counts(graph)
    result = {
        'user_id': graph.graph['user_id'], 'number_of_nodes': nodes, 'number_of_edges': edges,
        'average_degree': average_degree(graph),
    }
    for name, fit in [('degree', fitting_degree_sequence(graph)),
                      ('degree_fraction', fitting_degree_fraction_sequence(graph))]:
        for key, value in zip(('distribution', 'p1', 'p2', 'parameter1', 'parameter2', 'xmin'), fit):
            result[f'{name}_{key}'] = value
    result['average_shortest_path_length'] = average_shortest_path_length(graph, normalize=False)
    result['average_clustering_coefficient'] = average_clustering_coefficient(graph)
    degree_r, degree_p, visit_r, visit_p, weighted_r, weighted_p = attribute_assortativities(graph)
    result.update(degree_assortativity=degree_r, degree_assortativity_p=degree_p,
                  visit_count_assortativity=visit_r, visit_count_assortativity_p=visit_p,
                  weighted_visit_count_assortativity=weighted_r,
                  weighted_visit_count_assortativity_p=weighted_p)
    return result


def calculate_topological_features(INPUT_PATH=r'./result/graph', OUTPUT_PATH=r'./result/basic_stats', num_processes=1):
    """Extract IMN features in filename order, ignoring unrelated files."""
    output = Path(OUTPUT_PATH)
    output.mkdir(parents=True, exist_ok=True)
    file_paths = sorted(Path(INPUT_PATH).rglob('G_*.json'))
    if not file_paths:
        raise FileNotFoundError(f'No IMNs found in {INPUT_PATH}')

    if num_processes and num_processes > 1:
        with Pool(processes=num_processes) as pool:
            stats_list = pool.map(topological_features_individual, file_paths)
    else:
        stats_list = [topological_features_individual(file_path) for file_path in file_paths]

    pd.DataFrame(stats_list).to_csv(output / 'topological_stats.csv', index=False)
