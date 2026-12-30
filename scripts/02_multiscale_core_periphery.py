"""Fit spatial containers, test core-periphery structure and summarize scales."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from _common import (
    RESULTS_ROOT,
    add_common_args,
    dataset_graph_dir,
    dataset_location_sequence_dir,
    expected_user_ids,
    selected_datasets,
)
from src.multiscale import CONTAINER_TABLE
from src.multiscale.container_partition import partition_community
from src.multiscale.core_periphery_detection import (
    add_significance_corrections,
    community_core_periphery_stats,
    filter_container,
)
from src.multiscale.summarize_scale_invariance import summarize_scale_invariance


def verify_containers(dataset: str, filtered: Path) -> None:
    """Check coverage and test status without loading the null-score arrays."""
    expected = expected_user_ids(dataset)
    keys = ["user_id", "module_unique_id"]
    raw = pd.read_csv(filtered.parent / CONTAINER_TABLE,
                      usecols=keys + ["weight_attribute", "analysis_status"])
    if set(raw.user_id.astype(str)) != expected or raw.duplicated(keys).any():
        raise ValueError(f"Incomplete or duplicate container rows: {dataset}")
    if not raw.weight_attribute.eq("movement_count").all():
        raise ValueError(f"Expected count-based tests: {dataset}")
    if not raw.analysis_status.isin(["ok", "skipped_threshold"]).all():
        raise ValueError(f"Unexpected test status: {dataset}")
    retained = pd.read_csv(filtered, usecols=keys + ["analysis_status"])
    if retained.duplicated(keys).any():
        raise ValueError(f"Duplicate retained container keys: {dataset}")
    if retained.empty or not retained.analysis_status.eq("ok").all():
        raise ValueError(f"Expected retained, tested containers: {dataset}")


def analyze_dataset(dataset: str) -> Path:
    """Return the filtered CSV consumed by the bootstrap and by step 03."""
    graph_dir = dataset_graph_dir(dataset)
    sequence_dir = dataset_location_sequence_dir(dataset)
    root = RESULTS_ROOT / dataset / "02_multiscale_core_periphery"
    module_dir = root / "container_partition"
    metric = "euclidean" if dataset == "D1_YJMob100K" else "haversine"
    processes = max(1, (os.cpu_count() or 1) - 4)
    print(f"Fitting spatial containers for {dataset} (processes={processes})", flush=True)
    completed, total = partition_community(
        str(sequence_dir), str(graph_dir), str(module_dir), distance_metric=metric,
        processes=processes,
    )
    if completed != total:
        raise RuntimeError(f"Only {completed}/{total} IMNs partitioned; see {module_dir}")

    # D1 uses 500 m grid cells. The haversine helper returns metres for D3.
    # LipWeighted and per-individual module IDs are built into the detection module.
    print(f"Testing core-periphery structure for {dataset} (processes={processes})", flush=True)
    stat_file = community_core_periphery_stats(
        GRAPH_PATH=graph_dir,
        MODULE_PATH=module_dir,
        OUTPUT_PATH=root,
        processes=processes,
        weight="movement_count",
        result_file_name=CONTAINER_TABLE,
        distance_metric=metric,
        distance_ratio=0.5 if dataset == "D1_YJMob100K" else 0.001,
        min_nodes=2,
        min_edges=1,
        significance_level=0.05,
    )
    filtered, summary = filter_container(
        stat_file,
        attr_1="module_size",
        attr_2="average_degree",
        attr_threshold_1=10,
        attr_threshold_2=2,
    )
    if not Path(summary).is_file():
        raise FileNotFoundError(f"Missing filter summary: {summary}")
    verify_containers(dataset, Path(filtered))
    add_significance_corrections(filtered)
    return Path(filtered)


def main() -> None:
    """Run the public analysis for the selected datasets, not private D2."""
    args = add_common_args(argparse.ArgumentParser()).parse_args()
    for dataset in selected_datasets(args.dataset):
        filtered = analyze_dataset(dataset)
        summary = filtered.parent / "scale_invariance_bootstrap_BH_summary.csv"
        foursquare = dataset == "D3_Foursquare"
        summarize_scale_invariance(
            {dataset: filtered}, summary,
            min_counts=(1, 2, 5, 10), min_scales=(0, 1), bins=9,
            n_boot=5000, random_state=42, min_count=1, min_scale=0,
            recompute_bootstrap=True, include_foursquare_scale1=foursquare,
        )
        extra = "_plus_Foursquare_10_1" if foursquare else ""
        compact = summary.with_name(f"{summary.stem}_min_count_1_min_scale_0{extra}.csv")
        for path in (summary, compact):
            if not path.is_file():
                raise FileNotFoundError(f"Missing scale summary: {path}")


if __name__ == "__main__":
    main()
