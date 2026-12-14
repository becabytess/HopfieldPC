"""Run the matched capacity sweeps and generate the comparison report."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

if __package__:
    from .run_config import run_arguments, run_directory
else:
    from run_config import run_arguments, run_directory

METHODS = (
    "fabricpc_control",
    "fixed_bank",
    "jku",
    "storkey",
    "ema",
    "kalman",
    "momentum",
    "hybrid",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    run_arguments(parser)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative.")

    directory = run_directory(args)
    features = directory / "encoder_features.npy"
    manifest = directory / "encoder_manifest.json"
    if not features.is_file() or not manifest.is_file():
        parser.error(
            "Run baseline_mnist_training.py to export the encoder features first."
        )
    scripts = Path(__file__).resolve().parent
    options = ["--run-dir", str(directory), "--seed", str(args.seed)]
    if args.smoke:
        options.append("--smoke")
    for script in (*METHODS, "plot_capacity"):
        read_steps = ["--retrieval-steps", "1"] if script == "jku" else []
        subprocess.run(
            [sys.executable, str(scripts / f"{script}.py"), *options, *read_steps],
            check=True,
        )


if __name__ == "__main__":
    main()
