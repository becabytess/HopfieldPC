"""Select FabricPC hyperparameters on the registered dataset's validation split."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from fabricpc.hopfield.benchmarks.fabricpc_tuning import _write_json, tune_fabricpc
from fabricpc.hopfield.benchmarks.frozen_energy import BenchmarkConfig

from .dataset_loader import dataset_arguments, load_dataset
from .tuning_ranges import SMOKE_RANGES, TUNING_RANGES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    dataset_arguments(parser)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--tuning-epochs", type=int, default=20)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    datasets, fingerprint = load_dataset(
        args.dataset, args.data_dir, smoke=args.smoke, download=not args.offline
    )
    config = BenchmarkConfig(
        seeds=(0,) if args.smoke else (0, 1, 2, 3),
        pretrain_epochs=1 if args.smoke else args.tuning_epochs,
        infer_steps=2 if args.smoke else 20,
        smoke=args.smoke,
        memory_layers=("hidden2",),
    )
    summary = tune_fabricpc(
        datasets["train"],
        datasets["validation"],
        config,
        args.run_dir / "tuning",
        ranges=SMOKE_RANGES if args.smoke else TUNING_RANGES,
        log_progress=False,
    )
    winner = summary["best"]
    path = args.run_dir / "best_tuned_values.txt"
    _write_json(
        path,
        {
            "dataset": args.dataset,
            "split_sha256": fingerprint,
            "config": {**asdict(config), **winner["settings"]},
            "winner": winner,
        },
    )
    print(f"Saved selected settings to {path}")


if __name__ == "__main__":
    main()
