"""Reuse each memory table across read settings in both JKU placements."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fabricpc.hopfield.benchmarks import frozen_energy as benchmark
from fabricpc.hopfield.benchmarks.fabricpc_tuning import _write_json

if __package__:
    from .baseline_mnist_training import frozen_features, lock_training_log
    from .capacity_common import run_sweep, softmax_reader, sweep_arguments
    from .compare_models import load_encoder_config
    from .data_loader import load_dataset
    from .jku import train_table
    from .plot_capacity import write_report
    from .run_config import JKU_VARIANTS, run_directory
else:
    from baseline_mnist_training import frozen_features, lock_training_log
    from capacity_common import run_sweep, softmax_reader, sweep_arguments
    from compare_models import load_encoder_config
    from data_loader import load_dataset
    from jku import train_table
    from plot_capacity import write_report
    from run_config import JKU_VARIANTS, run_directory


def export_hidden1(directory, manifest, config, *, offline):
    """Export hidden1 features from the saved baseline, with the class free."""
    output = directory / "encoder_layers" / "hidden1"
    output.mkdir(parents=True, exist_ok=True)
    features_path = output / "encoder_features.npy"
    manifest_path = output / "encoder_manifest.json"
    baseline_id = {
        name: manifest[name]
        for name in ("checkpoint_sha256", "split_sha256", "features_sha256")
    }
    with (output / ".export.lock").open("a") as lock:
        lock_training_log(lock, blocking=True)
        if features_path.is_file() and manifest_path.is_file():
            cached = json.loads(manifest_path.read_text())
            if cached.get("baseline") == baseline_id:
                return output

        data, split = load_dataset(
            manifest["dataset"], smoke=config.smoke, download=not offline
        )
        if split != manifest["split_sha256"]:
            raise ValueError("The input split differs from the saved baseline split.")
        x, y = data["train"]
        structure = benchmark.build_graph(x.shape[1], y.shape[1], config)
        names, tree = benchmark._checkpoint_layout(structure)
        params = benchmark._read_checkpoint(
            directory / "fabricpc.npz", names, tree, manifest["checkpoint_sha256"]
        )
        features = frozen_features(
            params,
            structure,
            data["train"],
            manifest["seed"],
            config.batch_size,
            layer="hidden1",
        )
        if not np.isfinite(features).all():
            raise FloatingPointError(
                "The baseline produced nonfinite hidden1 features."
            )
        with TemporaryDirectory(dir=output) as temporary:
            staged = Path(temporary) / features_path.name
            np.save(staged, features, allow_pickle=False)
            staged.replace(features_path)
        _write_json(
            manifest_path,
            {
                "baseline": baseline_id,
                "shape": list(features.shape),
                "features_sha256": benchmark._fingerprint([features]),
                "layer": "hidden1",
            },
        )
    print(f"Exported hidden1 features to {features_path}", flush=True)
    return output


def prepare_tables(patterns, args):
    trained = train_table(patterns, args.write_beta, args.write_retrieval_steps, args)
    return patterns, trained


def read_frozen(tables, beta, args):
    return softmax_reader(tables[0], beta, steps=args.retrieval_steps)


def read_trained(tables, beta, args):
    return softmax_reader(tables[1], beta, steps=args.retrieval_steps)


def add_arguments(parser):
    parser.add_argument("--write-beta", type=float, default=20.0)
    parser.add_argument("--write-retrieval-steps", type=int, default=1)
    parser.add_argument("--offline", action="store_true")


def main(variant):
    method = f"jku_{variant}"
    args = sweep_arguments(
        method, retrieval_sweep=True, add_arguments=add_arguments, width=64
    )
    if (
        not math.isfinite(args.write_beta)
        or args.write_beta <= 0
        or args.write_retrieval_steps < 1
    ):
        raise ValueError("Write beta and write retrieval passes must be positive.")

    directory = run_directory(args)
    wants_encoder = "encoder" in args.sources
    manifest_path = directory / "encoder_manifest.json"
    manifest = None
    config = None
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        config = load_encoder_config(directory, manifest)
    elif wants_encoder:
        raise FileNotFoundError(
            "Run baseline_mnist_training.py to export the baseline features."
        )
    widths = dict(
        zip(
            benchmark.HIDDEN_LAYERS,
            config.hidden_widths if config else (256, 64),
            strict=True,
        )
    )
    readers = {"frozen": (read_frozen, False), "trained": (read_trained, True)}
    for layer in JKU_VARIANTS[variant]:
        inputs = directory
        if layer == "hidden1" and wants_encoder:
            inputs = export_hidden1(directory, manifest, config, offline=args.offline)
        output = directory / "jku_capacity" / variant / layer
        settings = argparse.Namespace(**{**vars(args), "dimension": widths[layer]})
        print(f"{method}/{layer} · d={settings.dimension}", flush=True)
        run_sweep(method, readers, settings, inputs, output, prepare=prepare_tables)
        write_report(output, seed=settings.seed)
