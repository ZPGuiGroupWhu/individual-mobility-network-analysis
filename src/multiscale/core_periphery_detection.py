"""Detect and test weighted core-periphery structure in individual containers (§2.6).

Each row represents one container. The raw table retains all modules; the
filtered table supplies the testing family for BH adjustment.
The local qtest returns (q_obs, q_null, significant, p_value).
The quality score is minus twice the loss for unordered pairs, so higher
scores indicate stronger core-periphery structure.
p_value = mean(q_null >= q_obs); significant = p_value <= significance_level.
BH correction uses retained modules within each dataset and partition method.
effect_size = (q_obs - mean(q_null)) / std(q_null, ddof=1).
Zero null variance gives a missing effect_size, not zero or infinity.
"""

import csv
import json
import os
import random
import zlib
from contextlib import nullcontext
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from src.utils.gislib import point_euclidean_dist, point_haversine_dist
from src.utils.io import read_graph
from src.multiscale.methods.core_periphery.lip_weighted import LipWeighted
from src.multiscale.methods.core_periphery.qtest import qtest


def read_modules(file_name, *, allow_empty=False):
    """Read and validate a module file produced by the partition stage."""
    with open(file_name, "r", encoding="utf-8") as file:
        payload = json.load(file)

    # ADM can legitimately assign no nodes; a missing modules field is still an error.
    if allow_empty and payload.get("modules") == []:
        return pd.DataFrame(columns=["module_id", "node_list", "depth", "level"]), payload
    df_comm = pd.DataFrame(payload.get("modules", []))
    required_columns = {"module_id", "node_list", "depth", "level"}
    missing_columns = required_columns.difference(df_comm.columns)
    if missing_columns:
        raise ValueError(f"Module file is missing columns: {sorted(missing_columns)}")
    if df_comm.empty:
        raise ValueError("Module file contains no modules")
    return df_comm, payload


def module_spatial_size(G, distance_metric="haversine"):
    """Return maximum pairwise distance in grid cells or metres; callers convert to km."""
    n = G.number_of_nodes()
    if n < 2:
        return np.nan

    coords = np.array(
        [(G.nodes[v]["loc"][1], G.nodes[v]["loc"][0]) for v in G.nodes()]
    )
    lon = coords[:, 0]
    lat = coords[:, 1]
    if distance_metric == "euclidean":
        dist_mat = point_euclidean_dist(
            lon[:, None], lat[:, None], lon[None, :], lat[None, :]
        )
    elif distance_metric == "haversine":
        dist_mat = point_haversine_dist(
            lon[:, None], lat[:, None], lon[None, :], lat[None, :]
        )
    else:
        raise ValueError(f"Unsupported distance metric: {distance_metric}")
    return np.max(dist_mat)


def erdos_renyi_weighted(G, weight="weight", weight_type="equal"):
    """Generate an equal-size random graph and assign reference edge weights."""
    n = G.number_of_nodes()
    m = G.number_of_edges()
    Gr = nx.gnm_random_graph(n, m)
    weights = np.array(
        [d.get(weight, 1.0) for _, _, d in G.edges(data=True)],
        dtype=float,
    )

    if weight_type == "equal":
        w = float(weights.mean())
        nx.set_edge_attributes(
            Gr,
            {e: w for e in Gr.edges()},
            name=weight,
        )
    elif weight_type == "same":
        np.random.shuffle(weights)
        for (u, v), w in zip(Gr.edges(), weights):
            Gr[u][v][weight] = float(w)
    else:
        raise ValueError(f"Unsupported weight type: {weight_type}")
    return Gr


def filter_container(
    file_name,
    attr_1="module_size",
    attr_2="average_degree",
    attr_threshold_1=10,
    attr_threshold_2=2,
    suffix="_filtered",
):
    """Keep both lower bounds inclusively, including mean degree exactly 2."""
    df = pd.read_csv(file_name)
    o_module_num = len(df)
    o_node_num = df["module_size"].sum()
    df["average_degree"] = 2 * df["module_edge_num"] / df["module_size"]
    df_filtered = df.loc[
        (df[attr_1] >= attr_threshold_1) & (df[attr_2] >= attr_threshold_2)
    ]

    d_module_num = len(df_filtered)
    d_node_num = df_filtered["module_size"].sum()
    removed_module_num = o_module_num - d_module_num
    removed_module_ratio = removed_module_num / o_module_num if o_module_num else np.nan
    removed_node_num = o_node_num - d_node_num
    removed_node_ratio = removed_node_num / o_node_num if o_node_num else np.nan

    base, ext = os.path.splitext(file_name)
    out_file = f"{base}{suffix}{ext}"
    summary_file = f"{base}{suffix}_summary.csv"
    df_filtered.to_csv(out_file, index=False)
    summary = pd.DataFrame(
        {
            "metric": [
                "original_module_num",
                "filtered_module_num",
                "removed_module_num",
                "removed_module_ratio",
                "original_node_num",
                "filtered_node_num",
                "removed_node_num",
                "removed_node_ratio",
            ],
            "value": [
                o_module_num,
                d_module_num,
                removed_module_num,
                removed_module_ratio,
                o_node_num,
                d_node_num,
                removed_node_num,
                removed_node_ratio,
            ],
        }
    )
    summary.to_csv(summary_file, index=False)
    print(f"Filtered dataframe saved to: {out_file}")
    print(f"Summary saved to: {summary_file}")
    return out_file, summary_file


def summarize_q(q_obs, q_rd):
    """Summarize a higher-is-better score using the null sample SD."""
    # LipWeighted returns a one-element list per network, not a scalar.
    q_obs = np.asarray(q_obs, dtype=float).item()
    q_rd = np.asarray(q_rd, dtype=float).reshape(-1)
    if len(q_rd) < 2:
        raise ValueError("At least two null scores are required for sample SD")
    if not np.isfinite(q_obs) or not np.isfinite(q_rd).all():
        raise ValueError("Observed and null Q values must be finite")
    q_null_mean = float(q_rd.mean())
    q_null_std = float(q_rd.std(ddof=1))
    # Protect against round-off in a theoretically constant null distribution.
    tolerance = 8 * np.finfo(float).eps * float(np.max(np.abs(q_rd)))
    zero_variance = float(np.ptp(q_rd)) <= tolerance
    return {
        "q_obs": q_obs,
        "q_null": q_rd.tolist(),
        "q_null_mean": q_null_mean,
        "q_null_std": q_null_std,
        "effect_size": np.nan if zero_variance else (
            (q_obs - q_null_mean) / q_null_std
        ),
        "effect_size_status": "zero_null_variance" if zero_variance else "ok",
    }


def core_periphery(G, significance_level=0.05, num_of_rand_net=500,
                   weight_type="equal", random_seed=None):
    """Return original node labels and all LipWeighted q-test diagnostics.

    G must have positive finite 'weight' on every edge. Random networks keep
    N and m; 'equal' assigns W/m to every edge (the existing analysis default),
    while 'same' shuffles the observed edge-weight collection. Every random
    network is independently repartitioned; core size is not held fixed.
    """
    if random_seed is not None:
        random.seed(int(random_seed))
        np.random.seed(int(random_seed) % (2**32))

    alg = LipWeighted()
    # Stable order gives consistent core labels when node strengths are tied.
    node_list = sorted(G.nodes())
    A = nx.to_scipy_sparse_array(
        G, nodelist=node_list, weight="weight", dtype=float, format="csr"
    )
    alg.detect(A)
    c = alg.get_pair_id()
    x = alg.get_coreness()
    c = {node: c[i] for i, node in enumerate(node_list)}
    x = {node: x[i] for i, node in enumerate(node_list)}
    # qtest mutates alg by detecting on random networks. Keep observed x above.
    q_obs, q_rd, significant, p_values = qtest(
        c, x, G, alg,
        significance_level=significance_level,
        num_of_rand_net=num_of_rand_net,
        null_model=partial(erdos_renyi_weighted, weight_type=weight_type),
        weight="weight",
        equal_core_num=False,
    )
    result = summarize_q(q_obs, q_rd)
    result.update(significant=bool(significant), p_value=float(p_values))
    return c, x, result


def community_core_periphery_stats_individual(
    module_file_name, G_file_name, distance_metric="haversine",
    distance_ratio=0.001, min_nodes=2, min_edges=1,
    significance_level=0.05, num_of_rand_net=500, weight_type="equal",
    weight="movement_count", random_seed=42, partition_method="container",
):
    """Analyze one IMN, retaining subthreshold containers as untested rows."""
    df_comm, module_metadata = read_modules(
        module_file_name, allow_empty=partition_method in ("adm", "grid")
    )
    G = read_graph(G_file_name)
    user_id = G.graph["user_id"]
    if module_metadata.get("user_id") not in (None, user_id):
        raise ValueError("Module/graph user_id mismatch")
    return analyze_modules(df_comm, G, distance_metric=distance_metric, distance_ratio=distance_ratio,
                           min_nodes=min_nodes, min_edges=min_edges, significance_level=significance_level,
                           num_of_rand_net=num_of_rand_net, weight_type=weight_type, weight=weight,
                           random_seed=random_seed, partition_method=partition_method, graph_file=Path(G_file_name).name)


def analyze_modules(df_comm, G, *, distance_metric="haversine", distance_ratio=0.001,
                    min_nodes=2, min_edges=1, significance_level=0.05, num_of_rand_net=500,
                    weight_type="equal", weight="movement_count", random_seed=42,
                    partition_method="container", graph_file=None):
    """Analyze an already fitted partition and graph in memory."""
    user_id = G.graph["user_id"]
    for _, _, data in G.edges(data=True):
        data["weight"] = float(data[weight])

    records = []
    for module_unique_id, (_, row) in enumerate(df_comm.iterrows()):
        nodes = list(row["node_list"])
        # NetworkX silently drops unknown nodes; reject a mismatched partition.
        missing_nodes = set(nodes).difference(G.nodes())
        if missing_nodes:
            raise ValueError(f"Container nodes absent from graph: {missing_nodes}")
        subG = G.subgraph(nodes).copy()
        n, m = subG.number_of_nodes(), subG.number_of_edges()
        seed = None if random_seed is None else (
            int(random_seed) + module_unique_id
        ) % (2**32)
        record = {
            "user_id": user_id, "partition_method": partition_method,
            "graph_file": graph_file,
            "module_id": row["module_id"],
            "module_unique_id": module_unique_id,
            "module_node_list": json.dumps(nodes, ensure_ascii=False),
            "module_depth": row["depth"], "module_level": row["level"],
            "module_size": n, "module_edge_num": m,
            "average_degree": 2 * m / n if n else np.nan,
            "module_spatial_size": np.nan,
            "cp_method": "LipWeighted", "weight_attribute": weight,
            "null_model": "gnm", "weight_type": weight_type,
            "significance_level": significance_level,
            "num_of_rand_net": num_of_rand_net, "random_seed": seed,
            "q_obs": np.nan, "q_null": "[]",
            "q_null_mean": np.nan, "q_null_std": np.nan,
            "p_value": np.nan, "significant": None, "effect_size": np.nan,
            "effect_size_status": "not_tested",
            "core_num": np.nan, "core_fraction": np.nan, "coreness": None,
            "analysis_status": "skipped_threshold",
        }
        if n >= min_nodes and m >= min_edges:
            record["module_spatial_size"] = float(
                module_spatial_size(subG, distance_metric) * distance_ratio
            )
            _, x, result = core_periphery(
                subG, significance_level, num_of_rand_net, weight_type, seed
            )
            result["q_null"] = json.dumps(result["q_null"], allow_nan=False)
            record.update(result)
            core_num = sum(value > 0 for value in x.values())
            record.update(
                core_num=core_num, core_fraction=core_num / n,
                coreness=json.dumps({str(k): float(v) for k, v in x.items()}),
                analysis_status="ok",
            )
        records.append(record)
    return pd.DataFrame(records)


def _analyze_job(job):
    """Unpack one job for serial or multiprocessing execution."""
    module_file_name, G_file_name, settings = job
    return community_core_periphery_stats_individual(
        module_file_name, G_file_name, **settings
    )


def add_significance_corrections(file_name):
    """Append BH p-values and flags for raw p-values to one CSV.

    Pass the filtered CSV: its retained containers form one testing family.
    Untested containers do not count towards the family size. Stream the large q_null column
    unchanged; only scalar test statistics are loaded together in memory.
    """
    file_name = Path(file_name)
    df = pd.read_csv(file_name, usecols=[
        "analysis_status", "p_value", "significance_level",
    ])
    tested = df["analysis_status"] == "ok"
    corrections = pd.DataFrame(index=df.index)
    p_column = "p_value_bh"
    sig_column = "significant_bh"
    corrections[p_column] = np.nan
    corrections[sig_column] = pd.Series(pd.NA, index=df.index, dtype="boolean")
    if tested.any():
        adjusted = multipletests(df.loc[tested, "p_value"], method="fdr_bh")[1]
        corrections.loc[tested, p_column] = adjusted
        corrections.loc[tested, sig_column] = (
            adjusted <= df.loc[tested, "significance_level"].to_numpy()
        )
    corrections = corrections.astype(object).where(corrections.notna(), "")
    temporary_file = file_name.with_suffix(".tmp")
    with file_name.open(encoding="utf-8", newline="") as source, temporary_file.open(
        "w", encoding="utf-8", newline=""
    ) as output:
        reader = csv.DictReader(source)
        columns = list(dict.fromkeys(reader.fieldnames + list(corrections.columns)))
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        for row, values in zip(reader, corrections.itertuples(index=False, name=None)):
            row.update(zip(corrections.columns, values))
            writer.writerow(row)
    temporary_file.replace(file_name)
    return str(file_name)


def community_core_periphery_stats(
    GRAPH_PATH, MODULE_PATH, OUTPUT_PATH, processes=1,
    result_file_name="core_periphery_LipWeighted_strength.csv", **settings
):
    """Match original graphs to containers and stream results to CSV.

    CSV includes all container rows; select analysis_status == 'ok' for analyses.
    Graph and container files must have matching relative paths. Errors propagate
    directly. Serial and parallel runs use deterministic per-graph seeds.
    """
    GRAPH_PATH, MODULE_PATH, OUTPUT_PATH = map(Path, (GRAPH_PATH, MODULE_PATH, OUTPUT_PATH))
    if not MODULE_PATH.is_dir():
        raise FileNotFoundError(f"Partition directory not found: {MODULE_PATH}")
    jobs = []
    for G_file in sorted(GRAPH_PATH.rglob("G_*.json")):
        relative_path = G_file.relative_to(GRAPH_PATH)
        module_file = MODULE_PATH / relative_path
        job_settings = dict(settings)
        seed = job_settings.get("random_seed", 42)
        if seed is not None:
            job_settings["random_seed"] = (
                int(seed) + zlib.crc32(relative_path.as_posix().encode("utf-8"))
            ) % (2**32)
        jobs.append((module_file, str(G_file), job_settings))
    if not jobs:
        raise RuntimeError(f"No JSON graph files found in {GRAPH_PATH}")
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    output_file = OUTPUT_PATH / result_file_name
    # Stream per-individual frames rather than retaining all B null scores in RAM.
    with (Pool(processes) if processes != 1 else nullcontext()) as pool:
        results = pool.imap(_analyze_job, jobs) if pool else map(_analyze_job, jobs)
        wrote_header, successful, empty_graphs = False, 0, 0
        temporary_file = output_file.with_suffix(".csv.tmp")
        with temporary_file.open("w", encoding="utf-8", newline="") as out:
            for index, frame in enumerate(results, start=1):
                if frame.empty:
                    empty_graphs += 1
                else:
                    frame.to_csv(out, index=False, header=not wrote_header)
                    wrote_header = True
                    successful += int((frame["analysis_status"] == "ok").sum())
                if index % 100 == 0 or index == len(jobs):
                    print(f"[Progress] {index}/{len(jobs)} graphs; {successful} tested containers")
    if not wrote_header:
        temporary_file.unlink()
        raise ValueError(f"All {empty_graphs} graphs have empty partitions in {MODULE_PATH}")
    temporary_file.replace(output_file)
    print(f"[Saved] {output_file}; graphs without modules: {empty_graphs}")
    return str(output_file)
