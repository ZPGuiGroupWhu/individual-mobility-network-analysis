"""Run the public reproducibility workflow in order."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent


def run(script_name: str, args: list[str]) -> None:
    """Run one workflow script with the current Python interpreter."""
    cmd = [sys.executable, str(SCRIPT_DIR / script_name), *args]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    """Run feature analysis, multiscale core-periphery detection, and compressibility analysis."""
    args = sys.argv[1:]
    for script in [
        "01_feature_analysis.py",
        "02_multiscale_core_periphery.py",
        "03_network_compressibility.py",
    ]:
        run(script, args)


if __name__ == "__main__":
    main()

