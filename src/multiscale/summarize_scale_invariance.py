"""Summarize paired cluster bootstrap estimates before and after BH adjustment."""

from pathlib import Path

import pandas as pd

from src.multiscale.scale_invariance import BH_FLAGS, bootstrap_bh_comparison


def summarize_bootstrap_outputs(datasets, min_counts, min_scales, output_csv, *,
                                bins=9, n_boot=5000, random_state=42):
    """One row per dataset, parameter combination and BH stage; CI level is 95%."""
    summaries = []
    for name, input_path in datasets.items():
        df = pd.read_csv(input_path, usecols=['user_id', 'module_spatial_size', 'analysis_status', *BH_FLAGS],
                         dtype={'user_id': 'string', **{col: 'boolean' for col in BH_FLAGS}})
        for min_scale in min_scales:
            print(f'{name}: min_scale={min_scale}, {n_boot} paired cluster draws', flush=True)
            result = bootstrap_bh_comparison(df, min_counts=min_counts, min_scale=min_scale,
                                             bins=bins, n_boot=n_boot, random_state=random_state)
            result.insert(0, 'dataset', name)
            summaries.append(result)
    summary = pd.concat(summaries, ignore_index=True)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_csv, index=False, encoding='utf-8-sig')
    print(f'[Saved] {len(summary)} rows: {output_csv}', flush=True)
    return summary


def organize_final_results(
    input_csv,
    output_csv,
    *,
    min_count=10,
    min_scale=0,
    include_foursquare_scale1=False,
):
    """Filter the final summary and export a compact reporting table."""
    input_csv = Path(input_csv)
    output_csv = Path(output_csv)
    summary = pd.read_csv(input_csv)
    selected = summary.loc[
        (summary["min_count"] == min_count)
        & (summary["min_scale"] == min_scale)
    ].copy()
    if selected.empty:
        raise ValueError(
            f"No rows match min_count={min_count} and min_scale={min_scale} "
            f"in {input_csv}"
        )

    if include_foursquare_scale1:
        extra = summary.loc[
            summary["dataset"].eq("D3_Foursquare")
            & summary["min_count"].eq(10)
            & summary["min_scale"].eq(1)
        ]
        if sorted(extra["correction"].tolist()) != ["after_BH", "before_BH"]:
            raise ValueError("Expected one before_BH and one after_BH row for "
                             "Foursquare (min_count=10, min_scale=1).")
        if (min_count, min_scale) != (10, 1):
            selected = pd.concat([selected, extra], ignore_index=True)

    def fmt(value):
        return "" if pd.isna(value) else f"{float(value):.4f}"

    def interval(metric):
        lower = selected[f"{metric}_ci_lower"]
        upper = selected[f"{metric}_ci_upper"]
        return [
            f"[{lo:.4f}, {hi:.4f}]" if pd.notna(lo) and pd.notna(hi) else ""
            for lo, hi in zip(lower, upper)
        ]

    organized = pd.DataFrame({
        "datasets": selected["dataset"].astype(str),
        "min_count": selected["min_count"],
        "min_scale": selected["min_scale"],
        "BH correction": selected["correction"].map({
            "before_BH": "No",
            "after_BH": "Yes",
        }),
        "Average probability": selected["overall_probability"].map(fmt),
        "probability_ci_95": interval("overall_probability"),
        "Maximum cross-scale difference": selected["max_scale_difference"].map(fmt),
        "difference_ci_95": interval("max_scale_difference"),
    })

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    organized.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(
        f"[Saved] {len(organized)} selected rows: {output_csv} "
        f"(min_count={min_count}, min_scale={min_scale})",
        flush=True,
    )
    return organized


def summarize_scale_invariance(
    files, output, *, min_counts, min_scales, bins, n_boot, random_state,
    min_count, min_scale, recompute_bootstrap, include_foursquare_scale1,
):
    """Build or reuse the bootstrap summary, then export the reporting table."""
    if recompute_bootstrap or not output.exists():
        summarize_bootstrap_outputs(
            files, min_counts=min_counts, min_scales=min_scales,
            output_csv=output, bins=bins, n_boot=n_boot, random_state=random_state,
        )
    suffix = '_plus_Foursquare_10_1' if include_foursquare_scale1 else ''
    organize_final_results(
        output, output.with_name(f'{output.stem}_min_count_{min_count}_min_scale_{min_scale}{suffix}.csv'),
        min_count=min_count, min_scale=min_scale, include_foursquare_scale1=include_foursquare_scale1,
    )
