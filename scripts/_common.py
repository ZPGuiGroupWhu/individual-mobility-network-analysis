"""Shared helpers for workflow scripts."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


RELEASE_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = Path(os.environ.get("IMN_RESULTS_DIR", RELEASE_ROOT / "results")).resolve()


if str(RELEASE_ROOT) not in sys.path:
    sys.path.insert(0, str(RELEASE_ROOT))


from src import PUBLIC_DATASETS
from src.utils.input_pairs import paired_files


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add shared command-line arguments."""
    parser.add_argument(
        "--dataset",
        default="all",
        choices=(*PUBLIC_DATASETS, "all"),
        help="Dataset to process.",
    )
    return parser


def selected_datasets(dataset: str) -> list[str]:
    """Return selected public datasets."""
    if dataset == "all":
        return list(PUBLIC_DATASETS)
    return [dataset]


def dataset_graph_dir(dataset: str) -> Path:
    """Return the IMN graph directory for a dataset."""
    return RELEASE_ROOT / "data" / dataset / "IMN"


def dataset_location_sequence_dir(dataset: str) -> Path:
    """Return the location-sequence directory for a dataset."""
    return RELEASE_ROOT / "data" / dataset / "location_sequence"


def expected_user_ids(dataset: str) -> set[str]:
    """Read user IDs from the current graph and sequence pairs."""
    pairs = paired_files(dataset_graph_dir(dataset), dataset_location_sequence_dir(dataset))
    ids = [sequence.stem.removeprefix("L_") for _, sequence in pairs]
    expected = set(ids)
    if not expected or len(expected) != len(ids):
        raise ValueError(f"Empty or duplicate input user IDs: {dataset}")
    return expected
