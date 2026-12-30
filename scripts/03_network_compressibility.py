"""Measure mean entropy reduction and random-walk entropy for retained containers."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from _common import add_common_args, dataset_graph_dir, RESULTS_ROOT, selected_datasets
from src.multiscale import FILTERED_TABLE
from src.compressibility.core_periphery_compressibility import compressibility_stat


def main() -> None:
    """Run entropy-enabled compressibility when filtered module tables exist."""
    parser = add_common_args(argparse.ArgumentParser())
    args = parser.parse_args()

    for dataset in selected_datasets(args.dataset):
        graph_dir = dataset_graph_dir(dataset)
        cp_dir = RESULTS_ROOT / dataset / "02_multiscale_core_periphery"
        container_file = cp_dir / FILTERED_TABLE

        if not container_file.exists():
            raise FileNotFoundError(f"Run step 02 first: missing {container_file}")

        print(f"Computing entropy metrics for {dataset}")
        output_dir = RESULTS_ROOT / dataset / "03_network_compressibility"
        metrics = compressibility_stat(
            GRAPH_PATH=str(graph_dir),
            CONTAINER_FILE=str(container_file),
            OUTPUT_PATH=str(output_dir),
            weight="movement_count",
            random_models=("er",),
            num_of_rand_net=10,
            timeout_per_graph=1200,
            use_parallel=False,
        )
        # Module IDs are local to each IMN. A skipped graph must not silently
        # reduce the number of containers passed from step 02 to step 03.
        keys = ["user_id", "module_unique_id"]
        expected = pd.read_csv(container_file, usecols=keys)
        if metrics.empty or expected.duplicated().any() or metrics.duplicated(keys).any():
            raise ValueError(f"Missing or duplicate container results for {dataset}")
        saved = pd.read_csv(output_dir / "compressibility_stats_with_entropy.csv",
                            usecols=keys + ["compressibility"])
        if not saved[keys].equals(metrics[keys].reset_index(drop=True)):
            raise ValueError(f"Incomplete saved compressibility results for {dataset}")
        undefined = metrics.random_walk_entropy_bits.eq(0)
        if not metrics.compressibility.isna().equals(undefined) or not np.isfinite(
            metrics.loc[~undefined, "compressibility"]
        ).all():
            raise ValueError(f"Invalid compressibility for {dataset}")
        values = metrics.drop(columns=keys + ["module_node_list", "compressibility"])
        if not np.isfinite(values.to_numpy()).all():
            raise ValueError(f"Nonfinite entropy metrics for {dataset}")
        if not pd.MultiIndex.from_frame(expected[keys]).sort_values().equals(
            pd.MultiIndex.from_frame(metrics[keys]).sort_values()
        ):
            raise ValueError(f"Incomplete compressibility results for {dataset}")


if __name__ == "__main__":
    main()
