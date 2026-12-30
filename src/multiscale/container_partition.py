"""Fit nested spatial containers to paired location sequences and IMNs (§2.5).

Each partition keeps the graph's relative filename. The JSON stores graph node
IDs, not location IDs, so it can be read directly by core_periphery_detection.
"""

import json
import os
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.input_pairs import paired_files, location_file_name_for_graph
from src.utils.io import log_error_jsonl, read_graph, read_location_sequence
from src.multiscale.methods.container_model.container_utils import (
    euclidean, get_container_labels, haversine,
)
from src.multiscale.methods.container_model.scale_by_scale_optim import ScalesOptim


def _remove_duplicate_modules(df, keep_depth="max"):
    """Retain one level for each distinct set of IMN nodes."""
    if keep_depth not in {"min", "max"}:
        raise ValueError("keep_depth must be either 'min' or 'max'")

    df = df.copy()
    df["node_tuple"] = df["node_list"].apply(lambda x: tuple(sorted(x)))

    ascending = True if keep_depth == "min" else False
    df = df.sort_values("depth", ascending=ascending)
    df = df.drop_duplicates(subset="node_tuple", keep="first")
    df = df.drop(columns="node_tuple")
    return df


def container_hierarchical_community(L, G, distance_metric="haversine"):
    """Map the optimizer's zero-based stop indices back to original graph nodes.

    The optimizer expects one coordinate pair per location and chronological
    labels indexing that array. A prefix of the fitted path identifies a
    container. Depth counts down from the entire IMN; level counts up from 1.
    """
    distance = {"euclidean": euclidean, "haversine": haversine}[distance_metric]
    locations = L[["location_id", "location_latitude", "location_longitude"]].drop_duplicates()
    locations = locations.set_index("location_id", verify_integrity=True).sort_index()
    if locations.empty or locations.index.hasnans or locations.isna().any().any():
        raise ValueError("Incomplete location sequence")
    node_by_location = {data["location_id"]: node for node, data in G.nodes(data=True)}
    if len(node_by_location) != len(G) or set(node_by_location) != set(locations.index):
        raise ValueError("Location IDs must match IMN nodes one to one")
    nodes = [node_by_location[key] for key in locations.index]
    optimizer = ScalesOptim(
        labels=locations.index.get_indexer(L["location_id"]),
        stop_locations=locations.to_numpy(),
        distance_func=distance,
        min_dist=1.2,
        min_diff=1,
        information_criterion="BIC",
        linkage_method="complete",
        bootstrap=True,
        bootstrap_iter=200,
        siglvl=0.05,
        verbose=False,
    )
    series, *_ = optimizer.find_best_scale()
    hierarchy = get_container_labels(series)
    rows = []
    for prefix, members in hierarchy.items():
        rows.append({
            "module_id": prefix[-1],
            "depth": len(prefix),
            "node_list": [nodes[i] for i in sorted(members)],
        })
    # Append the full IMN last, as in the study: row order affects module IDs and seeds.
    rows.append({"module_id": 0, "depth": 0, "node_list": nodes})
    modules = pd.DataFrame(rows)
    modules["level"] = modules["depth"].max() + 1 - modules["depth"]
    return _remove_duplicate_modules(modules)


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_modules(df_comm, G, output_file_name):
    """Write the stable interchange format consumed by the second stage."""
    records = df_comm[["module_id", "node_list", "depth", "level"]].to_dict("records")
    payload = {
        "user_id": G.graph.get("user_id"),
        "modules": records,
    }

    os.makedirs(os.path.dirname(output_file_name), exist_ok=True)
    with open(output_file_name, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2, default=_json_default)


def partition_community_individual(
    L_file_name,
    G_file_name,
    output_file_name,
    error_log_path,
    distance_metric="haversine",
):
    """Partition one individual's mobility network and persist its modules."""
    try:
        L = read_location_sequence(L_file_name)
        G = read_graph(G_file_name)
        if set(L["user_id"]) != {G.graph["user_id"]}:
            raise ValueError("Location sequence and IMN user IDs do not match")
        df_comm = container_hierarchical_community(L, G, distance_metric=distance_metric)
        write_modules(df_comm, G, output_file_name)
        print(f"[DONE] {G.graph.get('user_id')} -> {output_file_name}")
        return True
    except Exception as e:
        error_info = {
            "time": datetime.now().isoformat(),
            "L_file": L_file_name,
            "G_file": G_file_name,
            "error_type": type(e).__name__,
            "error_message": str(e),
        }
        print(f"[ERROR] {G_file_name}: {e}")
        log_error_jsonl(error_info, error_log_path)
        return False


def partition_community(
    LOC_SEQ_PATH,
    GRAPH_PATH,
    OUTPUT_PATH,
    distance_metric="haversine",
    processes=None,
):
    """Run container-model partitioning for every JSON graph in a directory."""
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    error_log_path = os.path.join(OUTPUT_PATH, "container_partition_errors.jsonl")
    args = [
        (str(sequence), str(graph), str(Path(OUTPUT_PATH) / graph.relative_to(GRAPH_PATH)),
         error_log_path, distance_metric)
        for graph, sequence in paired_files(GRAPH_PATH, LOC_SEQ_PATH)
    ]

    worker_count = processes or max(1, (os.cpu_count() or 1) - 2)
    with Pool(processes=worker_count) as pool:
        results = pool.starmap(partition_community_individual, args)

    success_count = sum(results)
    print(f"Partitioned {success_count}/{len(results)} graphs; output: {OUTPUT_PATH}")
    return success_count, len(results)
