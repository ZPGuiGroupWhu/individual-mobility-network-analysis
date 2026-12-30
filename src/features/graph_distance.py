"""Alternative pair distances, neither the sequence edit distance in §2.3."""

import os
import networkx as nx
import pandas as pd
from math import comb
from src.utils.gislib import point_haversine_dist, point_euclidean_dist
import random
from src.utils.io import read_graph
import numpy as np


def rooted_graph_edit_distance(G1_file_name, G2_file_name, node_cost_type='lnglat', distance_parameter=2, normalize=True):
    """Rooted NetworkX graph edit distance; denominator includes edges."""
    G1 = read_graph(G1_file_name)
    G2 = read_graph(G2_file_name)
    # Cache for distance calculations
    distance_cache = {}

    # Define node substitution cost function
    def node_subst_cost(n1, n2):
        # Convert the location lists to tuples for hashing
        key = (tuple(n1['loc']), tuple(n2['loc']))

        # Check if the distance is already calculated
        if key in distance_cache:
            return distance_cache[key]

        lon1, lat1 = n1['loc'][1], n1['loc'][0]  # (longitude, latitude)
        lon2, lat2 = n2['loc'][1], n2['loc'][0]

        if node_cost_type == 'lnglat':
            dis = point_haversine_dist(lon1, lat1, lon2, lat2) / 1000  # Convert to kilometers
        elif node_cost_type == 'grid':
            dis = point_euclidean_dist(lon1, lat1, lon2, lat2) * 0.5  # Convert grid distance to kilometers
        else:
            raise ValueError("Unsupported node cost type. Please use 'lnglat' or 'grid'.")

        # Distance normalization
        cost = dis / (distance_parameter + dis)
        distance_cache[key] = cost  # Cache the result
        return cost

    # Calculate edit distance
    edit_distance = nx.algorithms.similarity.graph_edit_distance(
        G1, G2, node_subst_cost=node_subst_cost,
        roots=(0, 0),
        timeout=120
    )

    # Normalize the edit distance if required
    if normalize:
        max_dist = max(G1.number_of_nodes() + G1.number_of_edges(),
                       G2.number_of_nodes() + G2.number_of_edges())
        edit_distance = edit_distance / max_dist

    return edit_distance


def visit_rank_distance(G1_file_name, G2_file_name, loc_type='lnglat', distance_parameter=2, normalize=True):
    """Match equal visit ranks without alignment and charge one per excess rank.

    The default substitution cost is d/(d+2) for d in km. Nonempty inputs
    normalize by the larger node count. Empty inputs return the raw length.
    """
    G1 = read_graph(G1_file_name)
    G2 = read_graph(G2_file_name)

    # Check if either graph is empty
    if G1.number_of_nodes() == 0 or G2.number_of_nodes() == 0:
        return max(G1.number_of_nodes(), G2.number_of_nodes())  # Return the number of nodes in the non-empty graph

    # Extract node attributes into DataFrames
    df_G1 = pd.DataFrame.from_dict(dict(G1.nodes(data=True)), orient='index')
    df_G2 = pd.DataFrame.from_dict(dict(G2.nodes(data=True)), orient='index')

    # Sort by visit count
    df_G1_sorted = df_G1.sort_values(by='visit_count', ascending=False).reset_index(drop=True)
    df_G2_sorted = df_G2.sort_values(by='visit_count', ascending=False).reset_index(drop=True)

    # Calculate the minimum and maximum lengths of the sorted DataFrames
    min_length = min(len(df_G1_sorted), len(df_G2_sorted))
    max_length = max(len(df_G1_sorted), len(df_G2_sorted))

    # Extract latitude and longitude from the sorted DataFrames
    loc_G1 = df_G1_sorted.loc[:min_length - 1, 'loc'].values
    lat1, lon1 = zip(*loc_G1)

    loc_G2 = df_G2_sorted.loc[:min_length - 1, 'loc'].values
    lat2, lon2 = zip(*loc_G2)

    # Select the distance calculation method
    if loc_type == 'grid':
        distances = point_euclidean_dist(lon1, lat1, lon2, lat2) * 0.5  # Calculate Euclidean distance
    elif loc_type == 'lnglat':
        distances = point_haversine_dist(lon1, lat1, lon2, lat2) / 1000  # Calculate Haversine distance in kilometers
    else:
        raise ValueError("Invalid location type used to calculate distance. Please use 'lnglat' or 'grid'.")

    # Normalize the distances
    distances = distances / (distance_parameter + distances)

    # Handle extra nodes by creating an array of ones
    extra_distance = np.ones(abs(max_length - min_length))
    distances = np.concatenate((distances, extra_distance))

    # Calculate the total distance
    total_distance = distances.sum()

    # Normalize the total distance if required
    if normalize:
        total_distance = total_distance / max_length

    return total_distance


def random_sampling_without_replacement(lst, N):
    # Calculate the maximum number of unique pairs
    max_pairs = comb(len(lst), 2)

    # Check if the requested number of samples exceeds the maximum possible
    if N > max_pairs:
        raise ValueError(
            f"Cannot sample {N} unique pairs from a list of length {len(lst)}. Maximum possible pairs is {max_pairs}.")

    sampled_set = set()

    while len(sampled_set) < N:
        sampled_pair = tuple(sorted(random.sample(lst, 2)))

        if sampled_pair not in sampled_set:
            sampled_set.add(sampled_pair)

    return sampled_set


def sample_graph_edit_distances(GRAPH_DIR=r'./GRAPH_DIR', GED_DIR=r'./GED_DIR', node_cost_type='lnglat', sample_size=100,
                 distance_parameter=2, normalize=True):
    file_names = os.listdir(GRAPH_DIR)
    sampled_file_pairs = random_sampling_without_replacement(file_names, sample_size)


    ged_results = pd.DataFrame(columns=['G1', 'G2', 'GED'])

    for pair in sampled_file_pairs:
        user1 = pair[0].split('.')[0]
        user2 = pair[1].split('.')[0]
        file1 = os.path.join(GRAPH_DIR, pair[0])
        file2 = os.path.join(GRAPH_DIR, pair[1])
        ged = rooted_graph_edit_distance(file1, file2, node_cost_type, distance_parameter, normalize)
        ged_results.loc[len(ged_results)] = [user1, user2, ged]

    ged_results.to_csv(os.path.join(GED_DIR, 'graph_edit_distance.csv'), index=False)


def sample_visit_rank_distances(GRAPH_DIR=r'./GRAPH_DIR', GED_DIR=r'./NSD_DIR', loc_type='lnglat', sample_size=100,
                 distance_parameter=2, normalize=True):
    file_names = os.listdir(GRAPH_DIR)
    sampled_file_pairs = random_sampling_without_replacement(file_names, sample_size)

    nsd_results = pd.DataFrame(columns=['G1', 'G2', 'visit_rank_distance'])

    for pair in sampled_file_pairs:
        user1 = pair[0].split('.')[0]
        user2 = pair[1].split('.')[0]
        file1 = os.path.join(GRAPH_DIR, pair[0])
        file2 = os.path.join(GRAPH_DIR, pair[1])
        nsd = visit_rank_distance(file1, file2, loc_type, distance_parameter, normalize)
        nsd_results.loc[len(nsd_results)] = [user1, user2, nsd]

    nsd_results.to_csv(os.path.join(GED_DIR, 'visit_rank_distance.csv'), index=False)
