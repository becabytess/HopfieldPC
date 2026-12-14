"""Select FabricPC hyperparameters on the registered dataset's validation split."""

from __future__ import annotations

import argparse
from dataclasses import asdict

from fabricpc.hopfield.benchmarks.fabricpc_tuning import tune_fabricpc
from fabricpc.hopfield.benchmarks.frozen_energy import BenchmarkConfig

if __package__:
    from .data_loader import dataset_arguments, load_dataset
    from .run_config import inference_steps, run_arguments, run_directory
    from .tuned_settings import edit_tuned_settings
    from .tuning_ranges import SMOKE_RANGES, TUNING_RANGES
else:
    from data_loader import dataset_arguments, load_dataset
    from run_config import inference_steps, run_arguments, run_directory
    from tuned_settings import edit_tuned_settings
    from tuning_ranges import SMOKE_RANGES, TUNING_RANGES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    dataset_arguments(parser)
    run_arguments(parser)
    parser.add_argument("--tuning-epochs", type=int, default=20)
    args = parser.parse_args()
    directory = run_directory(args)
    datasets, fingerprint = load_dataset(
        args.dataset, smoke=args.smoke, download=not args.offline
    )
    config = BenchmarkConfig(
        seeds=(0,) if args.smoke else (0, 1, 2, 3),
        pretrain_epochs=1 if args.smoke else args.tuning_epochs,
        infer_steps=inference_steps(args.smoke),
        smoke=args.smoke,
        memory_layers=("hidden2",),
    )
    summary = tune_fabricpc(
        datasets["train"],
        datasets["validation"],
        config,
        directory / "tuning" / f"t{config.infer_steps}",
        ranges=SMOKE_RANGES if args.smoke else TUNING_RANGES,
        log_progress=False,
    )
    winner = summary["best"]
    path = directory / "best_tuned_values.txt"
    with edit_tuned_settings(path) as saved:
        saved.update(
            dataset=args.dataset,
            split_sha256=fingerprint,
            config={**asdict(config), **winner["settings"]},
            winner=winner,
        )
    print(f"Saved selected settings to {path}")


if __name__ == "__main__":
    main()
