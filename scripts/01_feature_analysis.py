"""Extract and process individual features, then summarize their dispersion."""

from __future__ import annotations

import argparse

from _common import (
    add_common_args,
    dataset_graph_dir,
    RESULTS_ROOT,
    dataset_location_sequence_dir,
    expected_user_ids,
    selected_datasets,
)
from src.features.compare_dispersion import process_datasets
from src.features.process_feature_data import process_spatial_features, process_topology_features
from src.features.spatial_features import calculate_spatial_features
from src.features.topological_features import calculate_topological_features


def main() -> None:
    """Compute topological and spatial features for selected public datasets."""
    parser = add_common_args(argparse.ArgumentParser())
    args = parser.parse_args()

    datasets = selected_datasets(args.dataset)
    for dataset in datasets:
        graph_dir = dataset_graph_dir(dataset)
        output_dir = RESULTS_ROOT / dataset / "01_feature_analysis"
        loc_seq_dir = dataset_location_sequence_dir(dataset)
        expected = expected_user_ids(dataset)
        print(f"Computing topological and spatial features for {dataset}")

        distance_metric = "euclidean" if dataset == "D1_YJMob100K" else "haversine"
        calculate_spatial_features(
            LOCATION_SEQUENCE_DIR=str(loc_seq_dir),
            GRAPH_DIR=str(graph_dir),
            FEATURES_DIR=str(output_dir),
            distance_metric=distance_metric,
            num_processes=1,
        )
        calculate_topological_features(str(graph_dir), str(output_dir), num_processes=1)

        spatial = process_spatial_features(output_dir)
        topology = process_topology_features(output_dir, 0.05)
        for table in (spatial, topology):
            if len(table) != len(expected) or set(table.user_id.astype(str)) != expected:
                raise ValueError(f"Incomplete or duplicate feature rows: {dataset}")

    # Pool individuals only after all selected datasets have been processed.
    process_datasets(dataset_combinations=None if args.dataset == "all" else [datasets])


if __name__ == "__main__":
    main()
