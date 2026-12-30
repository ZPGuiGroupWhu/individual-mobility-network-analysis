# Adapted from Alessandretti and Aslak, scales_human_mobility (GPL-3.0-or-later); see notices/.
"""Distance, bootstrap and hierarchy helpers for container-model fitting."""

from collections import defaultdict
from multiprocessing import Pool

import numpy as np

from .scale_fitter_no_grid import (
    compute_cell_attractiveness, find_cell_p_change, total_likelihood,
)


def _worker_bootstrap_pval(inputs):
    seed, N, source_target, cell_attractiveness, fitted_cell_p_change, source_target_prev, cell_attractiveness_prev, fitted_cell_p_change_prev = inputs
    np.random.seed(seed)
    random_indices = np.random.randint(0, N, 300)
    L = total_likelihood(source_target[random_indices], cell_attractiveness, fitted_cell_p_change)
    np.random.seed(seed + 1)
    random_indices = np.random.randint(0, N, 300)
    L_prev = total_likelihood(source_target_prev[random_indices], cell_attractiveness_prev, fitted_cell_p_change_prev)
    return L, L_prev


def bootstrap_pval(series_prev, series, stat_test, num_iter=1000, nprocs=10):
    """Compare adjacent hierarchies using resampled transitions.

    Return the p-value and the two negative log-likelihood samples. This
    optional fitting test is separate from the user-level scale bootstrap.
    """
    # Number of trips
    N = len(series) - 1
    n_scales = len(series[0])
    n_scales_prev = len(series_prev[0])

    if n_scales != n_scales_prev + 1:
        raise ValueError("A candidate must add exactly one scale")

    # Reshape to trips
    source_target = np.stack([series[:-1], series[1:]], axis=1)
    source_target_prev = np.stack([series_prev[:-1], series_prev[1:]], axis=1)

    # Cell attractiveness and cell p change of current
    cell_attractiveness = {}
    compute_cell_attractiveness(series, cell_attractiveness, 0)
    fitted_cell_p_change,_ = find_cell_p_change(source_target, n_scales, series)

    # Cell attractiveness and cell p change of prev
    cell_attractiveness_prev = {}
    compute_cell_attractiveness(series_prev, cell_attractiveness_prev, 0)
    fitted_cell_p_change_prev,_ = find_cell_p_change(source_target_prev, n_scales_prev, series_prev)

    inputs = []
    for seed in range(num_iter):
        inputs.append((seed, N, source_target, cell_attractiveness, fitted_cell_p_change, source_target_prev, cell_attractiveness_prev, fitted_cell_p_change_prev))

    if nprocs > 1:
        p = Pool(nprocs)
        result = p.map(_worker_bootstrap_pval, inputs)
    else:
        result = map(_worker_bootstrap_pval, inputs)

    L_vec, L_prev_vec = [], []
    for L, L_prev in result:
        L_vec.append(L)
        L_prev_vec.append(L_prev)

    if nprocs > 1:
        p.close()

    if stat_test is None:
        pval = np.mean(np.array(L_vec) >= np.array(L_prev_vec))
    else:
        pval = stat_test(L_vec, L_prev_vec)[1]

    return pval, L_vec, L_prev_vec


def haversine(points_a, points_b, radians=False):
    """
    Calculate the great-circle distance between points_a and points_b
    points_a and points_b can be a single points or lists of points.

    Author: Piotr Sapiezynski
    Source: https://github.com/sapiezynski/haversinevec

    Returns distances in metres.
    """
    def _split_columns(array):
        if array.ndim == 1:
            return array[0], array[1] # just a single row
        else:
            return array[:,0], array[:,1]

    if radians:
        lat1, lon1 = _split_columns(points_a)
        lat2, lon2 = _split_columns(points_b)

    else:
        # Convert all latitudes/longitudes from decimal degrees to radians
        lat1, lon1 = _split_columns(np.radians(points_a))
        lat2, lon2 = _split_columns(np.radians(points_b))

    # calculate haversine
    lat = lat2 - lat1
    lon = lon2 - lon1

    d = np.sin(lat * 0.5) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(lon * 0.5) ** 2
    h = 2 * 6371e3 * np.arcsin(np.sqrt(d))
    return h  # in meters


def euclidean(points_a, points_b, **kwargs):
    """Return Euclidean distances in the original grid units."""
    if len(points_a.shape) > len(points_b.shape):
        points_b = points_b.reshape([-1] + list(points_a.shape[1:]))
    elif len(points_b.shape) > len(points_a.shape):
        points_a = points_a.reshape([-1] + list(points_b.shape[1:]))
    return np.sqrt(np.sum((points_a.T - points_b.T)**2, axis=0))


def general_pdist(points, distance_function=haversine):
    """
    Calculate the distance between each pair in a set of points given a distance function.

    Author: Piotr Sapiezynski
    Source: https://github.com/sapiezynski/haversinevec

    Input
    -----
        points : array-like (shape=(N, 2))
            (lat, lon) in degree or radians (default is degree)

    Output
    ------
        result : array-like (shape=(N*(N-1)//2, ))
    """
    c = points.shape[0]
    result = np.zeros((c*(c-1)//2,), dtype=np.float64)
    vec_idx = 0

    for idx in range(0, c-1):
        ref = points[idx]
        temp = distance_function(points[idx+1:c,:], ref, radians=False)
        result[vec_idx:vec_idx+temp.shape[0]] = temp
        vec_idx += temp.shape[0]
    return result


def get_container_labels(series):
    """Map each coarse-to-fine prefix to the stop indices below it."""
    scale = len(series[0])
    containers = np.unique(series, axis=0)
    container_hierarchy = defaultdict(set)

    for cell in containers:
        for s in range(scale-1):
            container_hierarchy[tuple(cell[:s+1])].add(cell[-1])
    return container_hierarchy
