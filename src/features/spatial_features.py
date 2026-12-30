"""Individual spatial features (§2.3 terminology) computed from location sequences."""

from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.gislib import point_haversine_dist, point_euclidean_dist
from src.utils.input_pairs import paired_files


def read_location_sequence_without_timezone(file_name):
    df = pd.read_csv(file_name)
    df["started_at"] = pd.to_datetime(df["started_at"].str[:-6], format="%Y-%m-%d %H:%M:%S")
    df["finished_at"] = pd.to_datetime(df["finished_at"].str[:-6], format="%Y-%m-%d %H:%M:%S")
    return df


def radius_of_gyration(L, method='quantity', distance_metric='haversine'):
    """
    RMS distance from the arithmetic coordinate mean, weighting each row once.
    Returns grid units or metres; graph visits may collapse consecutive repeats.

    :param L: DataFrame containing longitude and latitude columns.
    :param method: Method to calculate radius of gyration (currently only 'quantity' is implemented).
    :param distance_metric: Distance metric to use ('euclidean' or 'haversine').
    :return: Radius of gyration as a float.
    """

    if distance_metric == 'euclidean':
        dist_func = point_euclidean_dist
    elif distance_metric == 'haversine':
        dist_func = point_haversine_dist
    else:
        print('Unsupported distance metric name. Using Euclidean distance calculation.')
        dist_func = point_euclidean_dist

    if method == 'quantity':
        lngs_lats = L[['longitude', 'latitude']].values
        center_lng = L['longitude'].mean()
        center_lat = L['latitude'].mean()
        rg = np.sqrt(np.mean([dist_func(lng, lat, center_lng, center_lat) ** 2.0 for lng, lat in lngs_lats]))
        return rg


def number_of_locations(L):
    """Number of distinct locations visited by the individual."""
    return L['location_id'].nunique()


def number_of_trips(L):
    """Return the number of trips for one individual."""
    return len(L)


def average_trip_length(L, distance_metric='haversine'):
    """
    Calculate the average trip length for one individual.

    Parameters
    ----------
    L : DataFrame
        A DataFrame containing 'longitude' and 'latitude' columns.

    distance_metric : str, optional
        The distance metric to use ('euclidean' or 'haversine'). Default is 'haversine'.

    Returns
    -------
    float
        Grid units or metres. Fewer than two rows raises ValueError.
    """
    if len(L) < 2:
        raise ValueError("At least two points are required to calculate trip length.")

    if distance_metric == 'euclidean':
        dist_func = point_euclidean_dist
    elif distance_metric == 'haversine':
        dist_func = point_haversine_dist
    else:
        dist_func = point_euclidean_dist

    lngs_lats = L[['longitude', 'latitude']]
    N = len(lngs_lats)
    total_distance = 0
    for i in range(N - 1):
        total_distance += dist_func(lngs_lats.iloc[i, 0], lngs_lats.iloc[i, 1],
                                    lngs_lats.iloc[i + 1, 0], lngs_lats.iloc[i + 1, 1])
    return total_distance / (N - 1)


def spatial_features_individual(file_name, distance_metric='haversine'):
    """Return the four individual spatial features in native distance units."""
    sequence = read_location_sequence_without_timezone(file_name)
    return {
        'user_id': sequence['user_id'][0],
        'number_of_locations': number_of_locations(sequence),
        'number_of_trips': number_of_trips(sequence),
        'average_trip_length': average_trip_length(sequence, distance_metric=distance_metric),
        'radius_of_gyration': radius_of_gyration(sequence, distance_metric=distance_metric),
    }


def calculate_spatial_features(
    LOCATION_SEQUENCE_DIR=r'./location_sequence', GRAPH_DIR=r'./OD',
    FEATURES_DIR=r'./result/spatial_features', distance_metric='haversine',
    num_processes=1,
):
    """Write spatial_stats.csv in metres. D1 coordinates count 500 m cells."""
    output = Path(FEATURES_DIR)
    output.mkdir(parents=True, exist_ok=True)
    jobs = [(seq, distance_metric) for _, seq in paired_files(GRAPH_DIR, LOCATION_SEQUENCE_DIR)]
    if num_processes and num_processes > 1:
        with Pool(processes=num_processes) as pool:
            rows = pool.starmap(spatial_features_individual, jobs)
    else:
        rows = [spatial_features_individual(path, distance_metric=metric) for path, metric in jobs]
    features = pd.DataFrame(rows)
    grid = 'D1_YJMob100K' in Path(LOCATION_SEQUENCE_DIR).parts
    for field in ['average_trip_length', 'radius_of_gyration']:
        if grid:
            features[field] = features[field] * 500
        features.rename(columns={field: field + '_m'}, inplace=True)
    features.to_csv(output / 'spatial_stats.csv', index=False)
