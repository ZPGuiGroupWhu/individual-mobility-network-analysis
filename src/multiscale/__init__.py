"""Shared filenames for the multiscale analysis and its downstream consumers."""

from pathlib import Path

CONTAINER_TABLE = "container_core_periphery_LipWeighted_strength.csv"
FILTERED_TABLE = Path(CONTAINER_TABLE).stem + "_filtered.csv"
