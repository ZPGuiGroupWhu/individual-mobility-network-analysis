"""Convert spatial distances to kilometres and label model comparisons."""

from pathlib import Path

import pandas as pd


def process_spatial_features(SPATIAL_DIR, output_dir=None):
    """Convert both distances once, always reading the raw metre table."""
    root = Path(SPATIAL_DIR)
    frame = pd.read_csv(root / 'spatial_stats.csv')
    for field in ('average_trip_length', 'radius_of_gyration'):
        frame[field + '_km'] = frame.pop(field + '_m') / 1000
    target = Path(output_dir) if output_dir is not None else root
    target.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target / 'processed_spatial_stats.csv', index=False)
    return frame


def process_topology_features(TOPOLOGY_DIR, alpha, output_dir=None):
    """Keep the original strict p < alpha flags, including comparison 1 only."""
    root = Path(TOPOLOGY_DIR)
    frame = pd.read_csv(root / 'topological_stats.csv')
    columns = ['user_id', 'number_of_nodes', 'number_of_edges', 'average_degree']
    for attr in ('degree', 'degree_fraction'):
        frame[attr + '_comparison_1_sig'] = frame[attr + '_p1'] < alpha
        columns.extend(attr + suffix for suffix in (
            '_distribution', '_comparison_1_sig', '_parameter1', '_parameter2'))
    columns.extend(['average_shortest_path_length', 'average_clustering_coefficient'])
    for attr in ('degree_assortativity', 'visit_count_assortativity'):
        frame[attr + '_sig'] = frame[attr + '_p'] < alpha
        columns.extend([attr, attr + '_sig'])
    frame = frame[columns]
    target = Path(output_dir) if output_dir is not None else root
    target.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target / 'processed_topological_stats.csv', index=False)
    return frame
