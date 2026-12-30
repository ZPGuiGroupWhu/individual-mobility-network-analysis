"""Calculate dispersion summaries for processed feature tables."""

import pandas as pd
import numpy as np
import os
from pathlib import Path

from src import PUBLIC_DATASETS

SPATIAL_COLUMNS = [
    'number_of_locations',
    'number_of_trips',
    'average_trip_length_km',
    'radius_of_gyration_km'
]

TOPO_COLUMNS = [
    'average_degree',
    'degree_parameter1',
    'average_clustering_coefficient',
    'average_shortest_path_length',
    'degree_assortativity',
    'visit_count_assortativity'
]

ASSORTATIVITY_COLUMNS = {'degree_assortativity', 'visit_count_assortativity'}


def calculate_statistics(series: pd.Series, df=None, column_name=None):
    """Summarize a feature, omitting CV and QCD for assortativity."""
    if column_name is None:
        column_name = series.name
    if column_name == 'degree_parameter1' and df is not None:
        series = series[df['degree_distribution'] == 'Truncated Power Law']

    values = series.dropna().values
    skip_ratios = column_name in ASSORTATIVITY_COLUMNS
    mean = median = variance = std = iqr = np.nan
    cv = qcd = '-' if skip_ratios else np.nan
    disp_index = np.nan

    if len(values):
        mean = np.mean(values)
        median = np.median(values)
        variance = np.var(values)
        std = np.std(values)
        q1, q3 = np.percentile(values, [25, 75])
        iqr = q3 - q1

        if not skip_ratios:
            mean_abs = np.mean(np.abs(values))
            cv = std / mean_abs if mean_abs != 0 else np.nan
            quartile_sum = np.abs(q1) + np.abs(q3)
            qcd = iqr / quartile_sum if quartile_sum != 0 else np.nan

        # §2.3: population variance and mean relative to the minimum.
        relative_mean = mean - np.min(values)
        denominator = variance + relative_mean
        if denominator != 0:
            disp_index = (variance - relative_mean) / denominator

    return pd.Series({
        'mean': mean, 'median': median, 'variance': variance, 'std': std, 'iqr': iqr,
        'cv': cv, 'qcd': qcd, 'disp_index': disp_index,
    })


def calculate_dataframe_statistics(df: pd.DataFrame, columns: list, feature_type: str, dataset_name: str):
    """
    Calculate summary statistics for selected columns in a DataFrame.
    """
    stats_dict = {}

    for column in columns:
        stats = calculate_statistics(df[column], df if feature_type == 'topological' else None, column)
        stats['feature_type'] = feature_type
        stats['dataset'] = dataset_name
        stats['feature_name'] = column
        stats_dict[column] = stats

    return pd.DataFrame.from_dict(stats_dict, orient='index')


def process_datasets(
        dataset_combinations=None,
        spatial_path_template=None,
        topo_path_template=None,
        output_path=None,
        spatial_columns=None,
        topo_columns=None,
):
    """
    Calculate dispersion summaries for selected dataset combinations.

    Parameters:
    -----------
    dataset_combinations : list of list
        Dataset groups to summarize. Each inner list is combined before
        calculating dispersion statistics.
    """
    spatial_columns = spatial_columns or SPATIAL_COLUMNS
    topo_columns = topo_columns or TOPO_COLUMNS

    root = Path(os.environ.get('IMN_RESULTS_DIR', Path(__file__).resolve().parents[2] / 'results'))
    if dataset_combinations is None:
        dataset_combinations = [[key] for key in PUBLIC_DATASETS] + [list(PUBLIC_DATASETS)]
    if spatial_path_template is None:
        spatial_path_template = os.path.join(
            root, '{dataset}', '01_feature_analysis', 'processed_spatial_stats.csv'
        )
    if topo_path_template is None:
        topo_path_template = os.path.join(
            root, '{dataset}', '01_feature_analysis', 'processed_topological_stats.csv'
        )

    all_datasets = list(dict.fromkeys(dataset for group in dataset_combinations for dataset in group))

    spatial_dfs = []
    topo_dfs = []

    for dataset in all_datasets:
        spatial_df = pd.read_csv(spatial_path_template.format(dataset=dataset),
                              usecols=spatial_columns)
        topo_df = pd.read_csv(topo_path_template.format(dataset=dataset),
                            usecols=topo_columns + ['degree_distribution'])

        spatial_df['dataset'] = dataset
        topo_df['dataset'] = dataset

        spatial_dfs.append(spatial_df)
        topo_dfs.append(topo_df)
    all_spatial_df = pd.concat(spatial_dfs, ignore_index=True)
    all_topo_df = pd.concat(topo_dfs, ignore_index=True)

    all_results = []

    for datasets in dataset_combinations:
        combination_name = ' + '.join(datasets)

        spatial_mask = all_spatial_df['dataset'].isin(datasets)
        topo_mask = all_topo_df['dataset'].isin(datasets)

        combined_spatial_df = all_spatial_df[spatial_mask].copy()
        combined_topo_df = all_topo_df[topo_mask].copy()

        del combined_spatial_df['dataset']
        del combined_topo_df['dataset']

        spatial_stats = calculate_dataframe_statistics(
            combined_spatial_df, spatial_columns, 'spatial', combination_name)
        topo_stats = calculate_dataframe_statistics(
            combined_topo_df, topo_columns, 'topological', combination_name)

        all_results.extend([spatial_stats, topo_stats])

    if not all_results:
        print("No results were generated. Please check the datasets and file paths.")
        return

    final_results = pd.concat(all_results, ignore_index=True)

    final_results = final_results[[
        'dataset', 'feature_type', 'feature_name',
        'mean', 'median', 'variance', 'std', 'iqr', 'cv', 'qcd', 'disp_index',
    ]]

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        final_results.to_csv(output_path, index=False)
        return

    # Keep each individual table local. The pooled statistics belong to every
    # participating dataset; they are computed once, not averaged across DIs.
    for dataset in all_datasets:
        folder = root / dataset / '01_feature_analysis'
        folder.mkdir(parents=True, exist_ok=True)
        local = final_results[final_results.dataset == dataset]
        if not local.empty:
            local.to_csv(folder / 'dispersion.csv', index=False)
        pooled_names = [' + '.join(group) for group in dataset_combinations
                        if len(group) > 1 and dataset in group]
        if pooled_names:
            pooled = final_results[final_results.dataset.isin(pooled_names)]
            pooled.to_csv(folder / 'dispersion_pooled.csv', index=False)
        print(f"Dispersion statistics saved to {folder}")
