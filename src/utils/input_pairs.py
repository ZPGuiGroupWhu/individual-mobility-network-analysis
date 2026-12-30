"""Join public IMNs and location sequences by identity, never directory order."""

from collections import Counter
from itertools import groupby, pairwise
from math import isclose
from pathlib import Path

import networkx as nx

from src.utils.io import read_graph, read_location_sequence


def location_file_name_for_graph(G_file_name, use_suffix_rule=False):
    """Keep the historical sample suffix; D3 graph names also have a country."""
    stem = Path(G_file_name).stem
    if use_suffix_rule:
        sample_suffix = ""
        if "_sample_" in stem:
            stem, sample_id = stem.rsplit("_sample_", 1)
            if sample_id.isdigit():
                sample_suffix = f"_sample_{sample_id}"
        return f"L_{stem.split('_')[-1]}{sample_suffix}.csv"
    if stem.startswith("G"):
        stem = "L" + stem[1:]
    return f"{stem}.csv"


def paired_files(graph_dir, sequence_dir):
    """Return (graph, sequence) paths, rejecting missing, extra or ambiguous IDs."""
    graph_dir, sequence_dir = Path(graph_dir), Path(sequence_dir)
    suffix = 'D3_Foursquare' in graph_dir.parts
    sequences = {p.name: p for p in sequence_dir.glob('L_*.csv') if p.is_file()}
    pairs = []
    used = set()
    for graph in sorted(graph_dir.rglob('G_*.json')):
        name = location_file_name_for_graph(graph, suffix)
        if name in used:
            raise ValueError(f'Ambiguous graph pairing for {name}')
        if name not in sequences:
            raise FileNotFoundError(f'Missing {name} for {graph.name}')
        used.add(name)
        pairs.append((graph, sequences[name]))
    if not pairs:
        raise FileNotFoundError(f'No IMNs in {graph_dir}')
    if sequences.keys() - used:
        raise ValueError(f'Unpaired location sequences: {sorted(sequences.keys() - used)}')
    return pairs


def validate_pair(graph_path, sequence_path):
    """Check the released §2.1 encoding, without rewriting or filtering any rows.

    Consecutive identical locations have no edge. In these files each such
    run counts as one graph visit, not necessarily one input sequence row.
    """
    graph = read_graph(graph_path)
    sequence = read_location_sequence(sequence_path)
    user_id = graph.graph['user_id']
    if set(sequence.user_id) != {user_id} or sequence_path.stem != f'L_{user_id}':
        raise ValueError(f'Inconsistent user ID: {graph_path.name}, {sequence_path.name}')
    if graph.is_directed() or graph.is_multigraph() or nx.number_of_selfloops(graph):
        raise ValueError(f'Expected a simple undirected IMN: {graph_path.name}')
    if not sequence.started_at.is_monotonic_increasing or sequence.location_id.isna().any():
        raise ValueError(f'Invalid chronological location sequence: {sequence_path.name}')
    coordinates = sequence[['longitude', 'latitude', 'location_longitude', 'location_latitude']]
    if coordinates.isna().any().any():
        raise ValueError(f'Missing coordinates: {sequence_path.name}')
    visits = [loc for loc, _ in groupby(sequence.location_id)]
    counts = Counter(visits)
    locations = {node: data['location_id'] for node, data in graph.nodes(data=True)}
    if len(counts) != len(graph) or set(counts) != set(locations.values()):
        raise ValueError(f'Location IDs do not match: {graph_path.name}')
    centers = sequence.drop_duplicates('location_id').set_index('location_id')
    for node, data in graph.nodes(data=True):
        center = centers.loc[locations[node]]
        lat, lon = data['loc']
        if not isclose(lat, center.location_latitude) or not isclose(lon, center.location_longitude):
            raise ValueError(f'IMN/sequence coordinate mismatch: {graph_path.name}, node {node}')
        count = counts[locations[node]]
        if data['visit_count'] != count or not isclose(data['visit_fraction'], count / len(visits)):
            raise ValueError(f'Invalid visit attributes: {graph_path.name}, node {node}')
    movements = Counter(frozenset(edge) for edge in pairwise(visits))
    if not movements or len(movements) != graph.number_of_edges():
        raise ValueError(f'Edge set does not match: {graph_path.name}')
    for u, v, data in graph.edges(data=True):
        count = movements[frozenset((locations[u], locations[v]))]
        if not count or data['movement_count'] != count or not isclose(
            data['movement_fraction'], count / (len(visits) - 1)
        ):
            raise ValueError(f'Invalid movement attributes: {graph_path.name}, edge {u}, {v}')
    return {'user_id': user_id, 'sequence_rows': len(sequence), 'visits': len(visits),
            'locations': len(graph), 'edges': len(movements),
            'movement_count_sum': sum(d['movement_count'] for _, _, d in graph.edges(data=True))}
