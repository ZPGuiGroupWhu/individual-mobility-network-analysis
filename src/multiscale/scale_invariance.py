"""Individual-level cluster bootstrap for core-periphery scale metrics.

Use summarize_scale_invariance.py for the dataset-level analysis.
"""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.multiscale import FILTERED_TABLE


# Process workers receive the cleaned data once through the initializer rather
# than pickling the full data frame for every bootstrap replicate.
_BOOTSTRAP_WORKER_STATE: Dict[str, Any] = {}


def _init_bootstrap_worker(
    clean_df: pd.DataFrame,
    user_groups: Dict[Any, np.ndarray],
    user_ids: np.ndarray,
    n_users: int,
    scale_col: str,
    significant_col: str,
    bins: Optional[int],
    binwidth: Optional[float],
    bin_type: str,
    base: float,
    min_count: int,
) -> None:
    global _BOOTSTRAP_WORKER_STATE
    _BOOTSTRAP_WORKER_STATE = {
        "clean_df": clean_df,
        "user_groups": user_groups,
        "user_ids": user_ids,
        "n_users": n_users,
        "scale_col": scale_col,
        "significant_col": significant_col,
        "bins": bins,
        "binwidth": binwidth,
        "bin_type": bin_type,
        "base": base,
        "min_count": min_count,
    }


def _bootstrap_chunk(seed_values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute a chunk of bootstrap replicates in one worker process."""
    state = _BOOTSTRAP_WORKER_STATE
    clean_df = state["clean_df"]
    user_groups = state["user_groups"]
    user_ids = state["user_ids"]
    n_users = state["n_users"]
    scale_col = state["scale_col"]
    significant_col = state["significant_col"]
    bins = state["bins"]
    binwidth = state["binwidth"]
    bin_type = state["bin_type"]
    base = state["base"]
    min_count = state["min_count"]

    overall_values = np.empty(len(seed_values), dtype=float)
    difference_values = np.empty(len(seed_values), dtype=float)
    for index, seed in enumerate(seed_values):
        rng = np.random.default_rng(int(seed))
        sampled_users = rng.choice(user_ids, size=n_users, replace=True)
        sampled_indices = np.concatenate(
            [user_groups[user_id] for user_id in sampled_users]
        )
        bootstrap_df = clean_df.iloc[sampled_indices]
        overall_values[index] = _overall_probability_from_records(
            bootstrap_df, significant_col
        )
        bootstrap_summary, _ = summarize_probability_by_bins(
            bootstrap_df, scale_col, significant_col, bins, binwidth, bin_type, base
        )
        difference_values[index] = _max_scale_difference(
            bootstrap_summary, min_count
        )
    return overall_values, difference_values


def _run_bootstrap_chunk_serial(
    seed_values: np.ndarray,
    clean_df: pd.DataFrame,
    user_groups: Dict[Any, np.ndarray],
    user_ids: np.ndarray,
    n_users: int,
    scale_col: str,
    significant_col: str,
    bins: Optional[int],
    binwidth: Optional[float],
    bin_type: str,
    base: float,
    min_count: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run the same chunk implementation without creating worker processes."""
    _init_bootstrap_worker(
        clean_df,
        user_groups,
        user_ids,
        n_users,
        scale_col,
        significant_col,
        bins,
        binwidth,
        bin_type,
        base,
        min_count,
    )
    return _bootstrap_chunk(seed_values)


def build_bin_edges(
    series: pd.Series,
    bins: Optional[int] = None,
    binwidth: Optional[float] = None,
    bin_type: str = "log",
    base: float = 10,
) -> np.ndarray:
    """Build strictly increasing bin edges and include the observed maximum."""
    if bin_type not in {"log", "linear"}:
        raise ValueError("bin_type must be 'log' or 'linear'.")
    if bin_type == "log" and (not np.isfinite(base) or base <= 1):
        raise ValueError("For log bins, base must be a finite number greater than 1.")
    if (bins is None) == (binwidth is None):
        raise ValueError("Specify exactly one of 'bins' or 'binwidth'.")

    clean_series = pd.to_numeric(series, errors="coerce").dropna()
    if bin_type == "log":
        clean_series = clean_series[clean_series > 0]
    if clean_series.empty:
        raise ValueError("Input series is empty after filtering.")

    min_value = float(clean_series.min())
    max_value = float(clean_series.max())

    if bins is not None:
        if not isinstance(bins, (int, np.integer)) or isinstance(bins, bool) or bins < 2:
            raise ValueError("'bins' must be an integer greater than or equal to 2.")
        bins = int(bins)
        if min_value == max_value:
            if bin_type == "log":
                center = np.log(min_value) / np.log(base)
                edges = base ** np.linspace(center - 0.5, center + 0.5, bins + 1)
            else:
                half_width = max(abs(min_value) * 0.5, 0.5)
                edges = np.linspace(min_value - half_width, min_value + half_width, bins + 1)
        elif bin_type == "log":
            edges = np.logspace(
                np.log(min_value) / np.log(base),
                np.log(max_value) / np.log(base),
                bins + 1,
                base=base,
            )
        else:
            edges = np.linspace(min_value, max_value, bins + 1)
    else:
        if (
            not isinstance(binwidth, (int, float, np.integer, np.floating))
            or isinstance(binwidth, bool)
            or not np.isfinite(binwidth)
            or binwidth <= 0
        ):
            raise ValueError("'binwidth' must be a positive number.")
        binwidth = float(binwidth)
        if bin_type == "log":
            log_min = np.log(min_value) / np.log(base)
            log_max = np.log(max_value) / np.log(base)
            if log_min == log_max:
                exponents = np.array([log_min - binwidth, log_min, log_min + binwidth])
            else:
                exponents = np.arange(log_min, log_max + binwidth, binwidth)
                if exponents.size < 2:
                    exponents = np.array([log_min, log_min + binwidth])
            edges = base ** exponents
        else:
            if min_value == max_value:
                edges = np.array([min_value - binwidth, min_value, min_value + binwidth])
            else:
                edges = np.arange(min_value, max_value + binwidth, binwidth)
                if edges.size < 2:
                    edges = np.array([min_value, min_value + binwidth])

    edges = np.asarray(edges, dtype=float)
    edges = edges[np.isfinite(edges)]
    edges = np.unique(edges)
    if edges.size < 2:
        raise ValueError("Unable to construct at least two distinct bin edges.")
    # pd.cut is right-closed; move/append the upper edge so max is never dropped.
    if edges[0] > min_value:
        # Round-off in base**log(min_value) must not create a tiny extra bin.
        edges[0] = min_value
    if edges[-1] <= max_value:
        edges[-1] = np.nextafter(max_value, np.inf)
    return edges


def summarize_probability_by_bins(
    df: pd.DataFrame,
    x_col: str = "module_spatial_size",
    y_col: str = "significant",
    bins: Optional[int] = None,
    binwidth: Optional[float] = None,
    bin_type: str = "log",
    base: float = 10,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Return probability and count for each non-empty scale interval."""
    bin_edges = build_bin_edges(
        df[x_col], bins=bins, binwidth=binwidth, bin_type=bin_type, base=base
    )
    summary_df = df[[x_col, y_col]].copy()
    summary_df[x_col] = pd.to_numeric(summary_df[x_col], errors="coerce")
    summary_df = summary_df.dropna(subset=[x_col, y_col])
    if bin_type == "log":
        summary_df = summary_df[summary_df[x_col] > 0]
    summary_df["bin"] = pd.cut(
        summary_df[x_col], bins=bin_edges, include_lowest=True
    )
    summary_df = (
        summary_df.groupby("bin", observed=True)[y_col]
        .agg(probability="mean", count="size")
        .reset_index()
    )
    summary_df["bin_center"] = summary_df["bin"].map(
        lambda interval: interval.mid
    ).astype(float)
    return summary_df[["bin", "bin_center", "probability", "count"]], bin_edges


def _max_scale_difference(
    summary_df: pd.DataFrame,
    min_count: int = 5,
) -> float:
    """Calculate the difference across bins that meet ``min_count``."""
    reliable_summary = _filter_summary_by_criteria(summary_df, min_count=min_count)
    probabilities = reliable_summary["probability"].dropna().to_numpy(dtype=float)
    if probabilities.size < 2:
        return np.nan
    return float(probabilities.max() - probabilities.min())


def _filter_summary_by_criteria(
    summary_df: pd.DataFrame,
    min_count: int,
) -> pd.DataFrame:
    """Retain bins that satisfy the minimum-count criterion."""
    if (
        not isinstance(min_count, (int, np.integer))
        or isinstance(min_count, bool)
        or min_count < 1
    ):
        raise ValueError("min_count must be a positive integer.")
    filtered = summary_df.copy()
    counts = pd.to_numeric(filtered["count"], errors="coerce")
    mask = counts >= int(min_count)
    return filtered.loc[mask].copy()


def _overall_probability_from_records(
    df: pd.DataFrame,
    significant_col: str,
) -> float:
    """Calculate the probability from the already filtered records."""
    probabilities = pd.to_numeric(
        df[significant_col], errors="coerce"
    ).dropna().to_numpy(dtype=float)
    if probabilities.size == 0:
        return np.nan
    return float(probabilities.mean())


def _filter_records_by_min_scale(
    df: pd.DataFrame,
    scale_col: str,
    min_scale: Optional[float],
) -> pd.DataFrame:
    """Apply the minimum spatial scale before binning or aggregation."""
    if min_scale is None:
        return df
    if (
        not isinstance(min_scale, (int, float, np.integer, np.floating))
        or isinstance(min_scale, bool)
        or not np.isfinite(min_scale)
    ):
        raise ValueError("min_scale must be a finite number or None.")
    scales = pd.to_numeric(df[scale_col], errors="coerce")
    filtered = df.loc[scales >= float(min_scale)].copy().reset_index(drop=True)
    if filtered.empty:
        raise ValueError("No records remain after applying min_scale.")
    return filtered


def _percentile_ci(values: np.ndarray) -> Tuple[float, float]:
    """Return a percentile CI, or NaNs when no valid bootstrap exists."""
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).any():
        return (np.nan, np.nan)
    ci_lower, ci_upper = np.nanpercentile(values, [2.5, 97.5])
    return float(ci_lower), float(ci_upper)


def _format_filename_value(value: Any) -> str:
    """Format a parameter value for a portable, unambiguous filename."""
    if value is None:
        return "none"
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "nan"
        text = format(float(value), ".15g")
    else:
        text = str(value)
    # Keep decimal points and minus signs readable while avoiding punctuation
    # that is inconvenient in filenames.
    return text.replace("-", "m").replace(".", "p")


def _clean_input(
    df: pd.DataFrame, user_col: str, scale_col: str, significant_col: str, bin_type: str
) -> pd.DataFrame:
    required = [user_col, scale_col, significant_col]
    missing_columns = [column for column in required if column not in df.columns]
    if missing_columns:
        raise KeyError(f"Missing required columns: {missing_columns}")

    clean_df = df[required].copy()
    original_significant = clean_df[significant_col].copy()
    clean_df[scale_col] = pd.to_numeric(clean_df[scale_col], errors="coerce")
    clean_df[significant_col] = pd.to_numeric(
        clean_df[significant_col], errors="coerce"
    )
    invalid_significant = original_significant.notna() & clean_df[significant_col].isna()
    if invalid_significant.any():
        raise ValueError(f"{significant_col!r} must contain only 0 or 1.")

    clean_df = clean_df.dropna(subset=required)
    clean_df = clean_df[np.isfinite(clean_df[scale_col])]
    if not clean_df[significant_col].isin([0, 1]).all():
        raise ValueError(f"{significant_col!r} must contain only 0 or 1.")
    if bin_type == "log":
        clean_df = clean_df[clean_df[scale_col] > 0].copy()
    if clean_df.empty:
        raise ValueError("No valid records remain after cleaning.")
    clean_df[significant_col] = clean_df[significant_col].astype(float)
    return clean_df.reset_index(drop=True)


def bootstrap_scale_invariance(
    df: pd.DataFrame,
    user_col: str = "user_id",
    scale_col: str = "module_spatial_size",
    significant_col: str = "significant",
    bins: Optional[int] = None,
    binwidth: Optional[float] = 0.5,
    bin_type: str = "log",
    base: float = 10,
    min_count: int = 5,
    min_scale: Optional[float] = None,
    n_boot: int = 5000,
    random_state: Optional[int] = 42,
    n_jobs: int = 1,
    output_dir: str = "./bootstrap_results",
) -> Dict[str, Any]:
    """Compute filtered scale metrics and individual-cluster bootstrap intervals.

    ``min_scale`` is applied to the complete record-level data before binning.
    ``min_count`` is then applied only to bins when computing the maximum
    cross-scale difference.
    """
    if not isinstance(n_boot, (int, np.integer)) or isinstance(n_boot, bool) or n_boot < 1:
        raise ValueError("n_boot must be a positive integer.")
    if (
        not isinstance(min_count, (int, np.integer))
        or isinstance(min_count, bool)
        or min_count < 1
    ):
        raise ValueError("min_count must be a positive integer.")
    if (
        not isinstance(n_jobs, (int, np.integer))
        or isinstance(n_jobs, bool)
        or n_jobs == 0
        or n_jobs < -1
    ):
        raise ValueError("n_jobs must be a positive integer or -1.")
    n_boot = int(n_boot)
    min_count = int(min_count)
    n_jobs = int(n_jobs)
    clean_df = _clean_input(df, user_col, scale_col, significant_col, bin_type)
    clean_df = _filter_records_by_min_scale(clean_df, scale_col, min_scale)

    # Validate the mutually exclusive bin arguments before doing bootstrap work.
    bin_summary, _ = summarize_probability_by_bins(
        clean_df, scale_col, significant_col, bins, binwidth, bin_type, base
    )
    overall_probability = _overall_probability_from_records(clean_df, significant_col)
    max_scale_difference = _max_scale_difference(
        bin_summary, min_count
    )

    user_groups = clean_df.groupby(user_col, sort=False).groups
    user_ids = np.asarray(list(user_groups.keys()), dtype=object)
    n_users = user_ids.size
    if n_users == 0:
        raise ValueError("No valid users remain after cleaning.")

    # Convert group indices once so both serial and parallel paths avoid
    # repeated dtype conversion.
    user_groups = {
        user_id: np.asarray(indices, dtype=int)
        for user_id, indices in user_groups.items()
    }
    if n_jobs == 1:
        rng = np.random.default_rng(random_state)
        seed_values = rng.integers(
            0, np.iinfo(np.uint64).max, size=n_boot, dtype=np.uint64
        )
        overall_values, difference_values = _run_bootstrap_chunk_serial(
            seed_values,
            clean_df,
            user_groups,
            user_ids,
            n_users,
            scale_col,
            significant_col,
            bins,
            binwidth,
            bin_type,
            base,
            min_count,
        )
    else:
        if n_jobs == -1:
            n_jobs = max(1, os.cpu_count() or 1)
        n_jobs = min(n_jobs, n_boot)
        seed_rng = np.random.default_rng(random_state)
        seed_values = seed_rng.integers(
            0, np.iinfo(np.uint64).max, size=n_boot, dtype=np.uint64
        )
        seed_chunks = [
            chunk for chunk in np.array_split(seed_values, n_jobs) if len(chunk)
        ]
        worker_args = (
            clean_df,
            user_groups,
            user_ids,
            n_users,
            scale_col,
            significant_col,
            bins,
            binwidth,
            bin_type,
            base,
            min_count,
        )
        with ProcessPoolExecutor(
            max_workers=n_jobs,
            initializer=_init_bootstrap_worker,
            initargs=worker_args,
        ) as executor:
            chunks = list(executor.map(_bootstrap_chunk, seed_chunks))
        overall_values = np.concatenate([chunk[0] for chunk in chunks])
        difference_values = np.concatenate([chunk[1] for chunk in chunks])

    overall_ci = _percentile_ci(overall_values)
    difference_ci = _percentile_ci(difference_values)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    overall_bootstrap_df = pd.DataFrame(
        {
            "record_type": ["observed"] + ["bootstrap"] * n_boot,
            "bootstrap_id": np.arange(n_boot + 1, dtype=int),
            "overall_probability": np.r_[overall_probability, overall_values],
        }
    )
    difference_bootstrap_df = pd.DataFrame(
        {
            "record_type": ["observed"] + ["bootstrap"] * n_boot,
            "bootstrap_id": np.arange(n_boot + 1, dtype=int),
            "max_scale_difference": np.r_[max_scale_difference, difference_values],
        }
    )
    result_suffix = (
        f"min_count_{_format_filename_value(min_count)}"
        f"_min_scale_{_format_filename_value(min_scale)}"
    )
    overall_csv_path = output_path / (
        f"overall_probability_bootstrap_{result_suffix}.csv"
    )
    difference_csv_path = output_path / (
        f"max_scale_difference_bootstrap_{result_suffix}.csv"
    )
    overall_bootstrap_df.to_csv(overall_csv_path, index=False, encoding="utf-8-sig")
    difference_bootstrap_df.to_csv(difference_csv_path, index=False, encoding="utf-8-sig")

    return {
        "overall_probability": overall_probability,
        "overall_probability_ci": overall_ci,
        "max_scale_difference": max_scale_difference,
        "max_scale_difference_ci": difference_ci,
        "bin_summary": bin_summary,
        "overall_bootstrap_df": overall_bootstrap_df,
        "difference_bootstrap_df": difference_bootstrap_df,
        "overall_csv_path": str(overall_csv_path),
        "difference_csv_path": str(difference_csv_path),
    }


def print_scale_invariance_results(results: Dict[str, Any]) -> None:
    """Print the two observed metrics, their CIs, and output paths."""
    def fmt(value: Any) -> str:
        return "NaN" if pd.isna(value) else f"{float(value):.4f}"

    print("Overall probability:")
    print(fmt(results["overall_probability"]))
    print("95% bootstrap CI:")
    print(f"({fmt(results['overall_probability_ci'][0])}, {fmt(results['overall_probability_ci'][1])})")
    print()
    print("Maximum cross-scale difference:")
    print(fmt(results["max_scale_difference"]))
    print("95% bootstrap CI:")
    print(f"({fmt(results['max_scale_difference_ci'][0])}, {fmt(results['max_scale_difference_ci'][1])})")
    print()
    print("Overall-probability CSV:")
    print(results["overall_csv_path"])
    print("Maximum-difference CSV:")
    print(results["difference_csv_path"])



# Keep the original three-dataset research interface separate from the public
# runner. The latter passes only the selected public datasets to the summary.
_RESULTS = Path(os.environ.get("IMN_RESULTS_DIR", Path(__file__).resolve().parents[2] / "results")).resolve()
DATASETS = tuple(
    {
        "name": key,
        "input_path": str(_RESULTS / key / "02_multiscale_core_periphery" / FILTERED_TABLE),
        "output_path": str(_RESULTS / key / "02_multiscale_core_periphery" / "scale_invariance"),
    }
    for key in ("D1_YJMob100K", "D2_VehicleStaySeq", "D3_Foursquare")
)
MERGED_DATASETS = DATASETS
MERGED_OUTPUT_DIR = str(_RESULTS / "merged" / "02_multiscale_core_periphery" / "scale_invariance")


def load_and_merge_datasets(
    datasets: Tuple[Dict[str, str], ...],
    user_col: str = "user_id",
    scale_col: str = "module_spatial_size",
    significant_col: str = "significant",
) -> pd.DataFrame:
    """Load and concatenate datasets while keeping users independent.

    User identifiers are prefixed with the dataset name before concatenation.
    This prevents equal raw IDs in different datasets from being treated as
    the same individual by the cluster bootstrap.
    """
    if not datasets:
        raise ValueError("datasets must contain at least one dataset configuration.")

    required_columns = [user_col, scale_col, significant_col]
    frames = []
    seen_names = set()
    for dataset in datasets:
        name = str(dataset.get("name", "")).strip()
        if not name:
            raise ValueError("Each dataset configuration must have a non-empty name.")
        if name in seen_names:
            raise ValueError(f"Duplicate dataset name: {name!r}")
        seen_names.add(name)
        input_path = Path(dataset["input_path"])
        if not input_path.is_file():
            raise FileNotFoundError(
                f"Input file for {name!r} does not exist: {input_path}"
            )
        frame = pd.read_csv(input_path, usecols=required_columns)
        # Namespace IDs across datasets; missing IDs remain missing and are
        # removed by _clean_input later.
        frame[user_col] = frame[user_col].astype("string").map(
            lambda value: f"{name}::{value}" if pd.notna(value) else pd.NA
        )
        frames.append(frame)

    return pd.concat(frames, ignore_index=True)


def run_dataset(
    dataset: Dict[str, str],
    *,
    bins: Optional[int] = None,
    binwidth: Optional[float] = 0.5,
    bin_type: str = "log",
    base: float = 10,
    min_count: int = 10,
    min_scale: Optional[float] = None,
    n_boot: int = 2000,
    random_state: Optional[int] = 42,
    n_jobs: int = 4,
) -> Dict[str, Any]:
    """Read one prepared CSV, run the analysis, and print its result."""
    input_path = Path(dataset["input_path"])
    if not input_path.is_file():
        raise FileNotFoundError(
            f"Input file for {dataset['name']!r} does not exist: {input_path}"
        )

    # All four files use the same schema; avoid reading unused large columns.
    required_columns = ["user_id", "module_spatial_size", "significant"]
    df = pd.read_csv(input_path, usecols=required_columns)
    results = bootstrap_scale_invariance(
        df,
        bins=bins,
        binwidth=binwidth,
        bin_type=bin_type,
        base=base,
        min_count=min_count,
        min_scale=min_scale,
        n_boot=n_boot,
        random_state=random_state,
        n_jobs=n_jobs,
        output_dir=dataset["output_path"],
    )
    print(f"\n===== {dataset['name']} =====")
    print(f"Input: {input_path}")
    print_scale_invariance_results(results)
    return results


def run_merged_datasets(
    datasets: Tuple[Dict[str, str], ...] = MERGED_DATASETS,
    *,
    output_dir: str = MERGED_OUTPUT_DIR,
    bins: Optional[int] = None,
    binwidth: Optional[float] = 0.5,
    bin_type: str = "log",
    base: float = 10,
    min_count: int = 10,
    min_scale: Optional[float] = None,
    n_boot: int = 5000,
    random_state: Optional[int] = 42,
    n_jobs: int = 2,
) -> Dict[str, Any]:
    """Merge configured datasets and run one cluster bootstrap analysis."""
    merged_df = load_and_merge_datasets(datasets)
    results = bootstrap_scale_invariance(
        merged_df,
        bins=bins,
        binwidth=binwidth,
        bin_type=bin_type,
        base=base,
        min_count=min_count,
        min_scale=min_scale,
        n_boot=n_boot,
        random_state=random_state,
        n_jobs=n_jobs,
        output_dir=output_dir,
    )
    print("\n===== Merged datasets =====")
    print("Datasets: " + ", ".join(str(d["name"]) for d in datasets))
    print(f"Rows before cleaning: {len(merged_df)}")
    print(f"Output directory: {Path(output_dir)}")
    print_scale_invariance_results(results)
    return results


def main(
    datasets: Tuple[Dict[str, str], ...] = DATASETS,
    *,
    merge_datasets: bool = True,
    merged_output_dir: str = MERGED_OUTPUT_DIR,
    bins: Optional[int] = 9,
    binwidth: Optional[float] = None,
    bin_type: str = "log",
    base: float = 10,
    min_count: int = 10,
    min_scale: Optional[float] = 1,
    n_boot: int =5000,
    random_state: Optional[int] = 42,
    n_jobs: int =4,
) -> Dict[str, Dict[str, Any]]:
    """Run merged or individual-dataset scale-invariance bootstrap.

    By default, the three configured datasets are merged and analyzed as one
    population. Set ``merge_datasets=False`` to retain the individual mode.
    """
    if not datasets:
        raise ValueError("datasets must contain at least one dataset configuration.")

    if merge_datasets:
        return {
            "merged": run_merged_datasets(
                datasets,
                output_dir=merged_output_dir,
                bins=bins,
                binwidth=binwidth,
                bin_type=bin_type,
                base=base,
                min_count=min_count,
                min_scale=min_scale,
                n_boot=n_boot,
                random_state=random_state,
                n_jobs=n_jobs,
            )
        }

    all_results: Dict[str, Dict[str, Any]] = {}
    for dataset in datasets:
        name = dataset["name"]
        if name in all_results:
            raise ValueError(f"Duplicate dataset name: {name!r}")
        all_results[name] = run_dataset(
            dataset,
            bins=bins,
            binwidth=binwidth,
            bin_type=bin_type,
            base=base,
            min_count=min_count,
            min_scale=min_scale,
            n_boot=n_boot,
            random_state=random_state,
            n_jobs=n_jobs,
        )
    return all_results




BH_FLAGS = ('significant', 'significant_bh')


def bootstrap_bh_comparison(df, *, min_scale=0, min_counts=(10, 100), bins=9,
                            n_boot=5000, random_state=42):
    """Compare fixed dataset-wide test decisions on paired individual bootstrap draws."""
    from functools import lru_cache

    if n_boot < 1 or not min_counts or min(min_counts) < 1:
        raise ValueError('Positive bootstrap and minimum bin counts are required')
    tested = df.loc[df['analysis_status'].eq('ok')]
    if tested[['user_id', *BH_FLAGS]].isna().any().any() or not tested[list(BH_FLAGS)].isin([0, 1]).all().all():
        raise ValueError('Each tested subnetwork requires a user ID and two binary decisions')
    scale = tested['module_spatial_size']
    clean = _filter_records_by_min_scale(tested.loc[np.isfinite(scale) & (scale > 0)],
                                         'module_spatial_size', min_scale)
    if clean.empty:
        raise ValueError('No positive spatial scales remain')
    user_codes, ids = pd.factorize(clean['user_id'], sort=False)
    order = np.argsort(clean['module_spatial_size'].to_numpy(), kind='stable')
    scales = clean['module_spatial_size'].to_numpy()[order]
    users = user_codes[order]
    flags = [clean[col].to_numpy(dtype=np.int64)[order] for col in BH_FLAGS]

    @lru_cache(maxsize=256)
    def bin_stops(lo, hi):
        # Match the original right-closed log bins, recomputed per replicate.
        edges = build_bin_edges(pd.Series([lo, hi]), bins=bins)
        return np.r_[0, scales.searchsorted(edges[1:-1], side='right'), len(scales)]

    def bin_totals(values, stops):
        return np.diff(np.r_[0, values.cumsum()][stops])

    def metrics(weights):
        present = weights != 0
        stops = bin_stops(scales[present.argmax()], scales[-1 - present[::-1].argmax()])
        counts = bin_totals(weights, stops)
        successes = np.stack([bin_totals(weights * flag, stops) for flag in flags])
        result = np.full((len(min_counts), len(flags), 2), np.nan)
        result[:, :, 0] = successes.sum(axis=1) / counts.sum()
        for j, threshold in enumerate(min_counts):
            keep = counts >= threshold
            if keep.sum() >= 2:
                result[j, :, 1] = np.ptp(successes[:, keep] / counts[keep], axis=1)
        return result

    observed = metrics(np.ones(len(clean), dtype=np.int64))
    draws = np.empty((n_boot, *observed.shape))
    seeds = np.random.default_rng(random_state).integers(
        0, np.iinfo(np.uint64).max, size=n_boot, dtype=np.uint64)
    for k, seed in enumerate(seeds):
        sampled = np.random.default_rng(seed).integers(len(ids), size=len(ids))
        # A user sampled twice contributes every one of their containers twice.
        draws[k] = metrics(np.bincount(sampled, minlength=len(ids))[users])

    rows = []
    for j, threshold in enumerate(min_counts):
        for i, stage in enumerate(('before_BH', 'after_BH')):
            row = dict(correction=stage, significance_column=BH_FLAGS[i], bins=bins,
                       min_scale=min_scale, min_count=threshold, n_users=len(ids),
                       n_subnetworks=len(clean), n_bootstrap=n_boot,
                       n_valid_difference=int(np.isfinite(draws[:, j, i, 1]).sum()))
            for m, metric in enumerate(('overall_probability', 'max_scale_difference')):
                row[metric] = observed[j, i, m]
                lower, upper = _percentile_ci(draws[:, j, i, m])
                row[f'{metric}_ci_lower'] = lower
                row[f'{metric}_ci_upper'] = upper
            rows.append(row)
    return pd.DataFrame(rows)
