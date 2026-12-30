"""Compare entropy and mean entropy reduction in retained containers and ER controls."""

import ast
from datetime import datetime
from multiprocessing import Pool, TimeoutError as MPTimeoutError
import os
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from src.compressibility.methods.entropy_metrics import graph_rate_distortion_metrics
from src.utils.io import read_graph, log_error_jsonl


def generate_random_graph(
        G,
        model="er",
        weight_attr="movement_count",
        seed=None
):
    """
    Generate a randomized version of G.

    Parameters
    ----------
    model : str
        - "er"              : Erdos-Renyi (same n, m)
        - "er_weight"       : ER + shuffled weights
        - "shuffle_weight"  : same edges, shuffled weights
        - "configuration"   : degree-preserving (unweighted)
    """
    rng = np.random.default_rng(seed)
    nodes = list(G.nodes())
    n = G.number_of_nodes()
    m = G.number_of_edges()

    if model == "er":
        Gr = nx.gnm_random_graph(n, m, seed=seed)
        return nx.relabel_nodes(Gr, dict(zip(range(n), nodes)))

    if model == "shuffle_weight":
        Gr = G.copy()
        weights = np.array(
            [d.get(weight_attr, 1.0) for _, _, d in G.edges(data=True)]
        )
        rng.shuffle(weights)
        for (u, v), w in zip(Gr.edges(), weights):
            Gr[u][v][weight_attr] = w
        return Gr

    if model == "er_weight":
        Gr = nx.gnm_random_graph(n, m, seed=seed)
        Gr = nx.relabel_nodes(Gr, dict(zip(range(n), nodes)))
        weights = np.array(
            [d.get(weight_attr, 1.0) for _, _, d in G.edges(data=True)]
        )
        rng.shuffle(weights)
        for (u, v), w in zip(Gr.edges(), weights):
            Gr[u][v][weight_attr] = w
        return Gr

    if model == "configuration":
        deg = [d for _, d in G.degree()]
        Gr = nx.configuration_model(deg, seed=seed)
        Gr = nx.Graph(Gr)
        Gr = nx.relabel_nodes(Gr, dict(zip(range(n), nodes)))
        return Gr

    raise ValueError(f"Unknown random model: {model}")


def graph_compressibility_stat_individual(
        G_file,
        container_df,
        weight='movement_count',
        random_models=("er",),
        num_of_rand_net=10,
        seed=42
):
    """One row per retained container. ER seeds restart at seed for each row.

    Empirical walks use movement counts. ER walks use unit weights; each
    output SD uses ddof=1. The caller records exceptions under OUTPUT_PATH.
    """
    G = read_graph(G_file)
    user_id = G.graph['user_id']

    container = container_df[
        container_df['user_id'] == user_id
    ].copy()

    results_mean = {m: [] for m in random_models}
    results_std = {m: [] for m in random_models}
    entropy_mean = {m: [] for m in random_models}
    entropy_std = {m: [] for m in random_models}
    reductions = []
    entropies = []

    for node_list in container['module_node_list']:

        if not node_list or not set(node_list).issubset(G):
            raise ValueError(f'Invalid container membership for {user_id}')

        subG = G.subgraph(node_list).copy()

        metrics = graph_rate_distortion_metrics(
            subG,
            weight=weight,
            mode="weighted"
        )
        reductions.append(metrics["mean_entropy_reduction"])
        entropies.append(metrics["random_walk_entropy"])

        for model in random_models:
            null_reductions = []
            null_entropies = []

            for i in range(num_of_rand_net):
                Gr = generate_random_graph(
                    subG,
                    model=model,
                    weight_attr=weight,
                    seed=seed + i
                )
                rand_metrics = graph_rate_distortion_metrics(
                    Gr,
                    weight=None if "weight" not in model else weight,
                    mode="weighted"
                )
                null_reductions.append(rand_metrics["mean_entropy_reduction"])
                null_entropies.append(rand_metrics["random_walk_entropy"])

            null_reductions = np.asarray(null_reductions, dtype=float)
            null_entropies = np.asarray(null_entropies, dtype=float)
            results_mean[model].append(np.nanmean(null_reductions))
            results_std[model].append(np.nanstd(null_reductions, ddof=1))
            entropy_mean[model].append(np.nanmean(null_entropies))
            entropy_std[model].append(np.nanstd(null_entropies, ddof=1))

    container["mean_entropy_reduction_bits"] = reductions
    container["random_walk_entropy_bits"] = entropies

    for model in random_models:
        container[f"mean_entropy_reduction_bits_{model}_mean"] = results_mean[model]
        container[f"mean_entropy_reduction_bits_{model}_std"] = results_std[model]
        container[f"random_walk_entropy_bits_{model}_mean"] = entropy_mean[model]
        container[f"random_walk_entropy_bits_{model}_std"] = entropy_std[model]

    # §2.7: normalize after component aggregation. Zero entropy gives undefined C.
    entropy = container["random_walk_entropy_bits"]
    container["compressibility"] = container["mean_entropy_reduction_bits"] / entropy.mask(entropy == 0)
    return container


def parse_node_list(x):
    if isinstance(x, list):
        return x
    if pd.isna(x):
        return []
    try:
        return ast.literal_eval(x)
    except Exception:
        return []


def compressibility_stat(
        GRAPH_PATH,
        CONTAINER_FILE,
        OUTPUT_PATH,
        weight='movement_count',
        random_models=("er",),
        num_of_rand_net=10,
        timeout_per_graph=600,
        use_parallel=True,
        num_processes=None
):
    """Collect results; timeout_per_graph applies only to parallel AsyncResult.get."""
    error_log = Path(OUTPUT_PATH) / 'compressibility_errors.jsonl'
    container_df = pd.read_csv(
        CONTAINER_FILE,
        usecols=['user_id', 'module_unique_id', 'module_node_list'],
        dtype={
            'user_id': 'int64',
            'module_unique_id': 'int64'
        }
    )
    container_df['module_node_list'] = container_df['module_node_list'].apply(parse_node_list)

    os.makedirs(OUTPUT_PATH, exist_ok=True)

    file_paths = [str(path) for path in sorted(Path(GRAPH_PATH).rglob('G_*.json'))]

    stats_list = []
    if use_parallel:
        if num_processes is None:
            pool_size = max(1, (os.cpu_count() or 1) - 4)
        else:
            pool_size = max(1, int(num_processes))

        with Pool(processes=pool_size) as pool:
            async_results = [
                pool.apply_async(
                    graph_compressibility_stat_individual,
                    args=(fp, container_df, weight, random_models, num_of_rand_net)
                )
                for fp in file_paths
            ]

            for fp, ar in zip(file_paths, async_results):
                try:
                    res = ar.get(timeout=timeout_per_graph)

                    if isinstance(res, pd.DataFrame) and not res.empty:
                        stats_list.append(res)
                    else:
                        print(f"[SKIP] Empty result: {fp}")

                except MPTimeoutError:
                    error_info = {
                        "time": datetime.now().isoformat(),
                        "G_file": fp,
                        "error_type": "TimeoutError",
                        "error_message": f"Exceed {timeout_per_graph} seconds"
                    }
                    print(f"[TIMEOUT] {fp}")
                    log_error_jsonl(error_info, error_log)
                    raise

                except Exception as e:
                    error_info = {
                        "time": datetime.now().isoformat(),
                        "G_file": fp,
                        "error_type": type(e).__name__,
                        "error_message": str(e)
                    }
                    print(f"[ERROR] {fp}: {e}")
                    log_error_jsonl(error_info, error_log)
                    raise
    else:
        for fp in file_paths:
            try:
                res = graph_compressibility_stat_individual(
                    fp,
                    container_df,
                    weight=weight,
                    random_models=random_models,
                    num_of_rand_net=num_of_rand_net
                )

                if isinstance(res, pd.DataFrame) and not res.empty:
                    stats_list.append(res)
                else:
                    print(f"[SKIP] Empty result: {fp}")

            except Exception as e:
                error_info = {
                    "time": datetime.now().isoformat(),
                    "G_file": fp,
                    "error_type": type(e).__name__,
                    "error_message": str(e)
                }
                print(f"[ERROR] {fp}: {e}")
                log_error_jsonl(error_info, error_log)
                raise

    stats_list = [df for df in stats_list if not df.empty]

    if len(stats_list) == 0:
        print("[WARNING] No valid core-periphery results.")
        return pd.DataFrame()

    stats_df = pd.concat(stats_list, ignore_index=True)

    stats_df.to_csv(
        os.path.join(OUTPUT_PATH, "compressibility_stats_with_entropy.csv"),
        index=False
    )

    return stats_df
