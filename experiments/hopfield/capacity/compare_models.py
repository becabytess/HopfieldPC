"""Compare trained classifiers using the same encoder and dataset splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import numpy as np

from fabricpc.hopfield.benchmarks import frozen_energy as benchmark

if __package__:
    from .baseline_mnist_training import lock_training_log
    from .data_loader import load_dataset
    from .run_config import run_arguments, run_directory
else:
    from baseline_mnist_training import lock_training_log
    from data_loader import load_dataset
    from run_config import run_arguments, run_directory

MODELS = {
    "fabricpc": ("fabricpc", "baseline"),
    "fixed": ("fixed", "frozen"),
    "jku_frozen": ("jku", "frozen"),
    "jku": ("jku", "trained"),
    "storkey": ("storkey", "adapted"),
    "ema": ("ema", "adapted"),
    "momentum": ("momentum", "adapted"),
    "kalman": ("kalman", "adapted"),
    "hybrid": ("hybrid", "adapted"),
}
FIELDS = (
    "comparison_id",
    "dataset",
    "method",
    "variant",
    "seed",
    "encoder_epochs",
    "memory_epochs",
    "inference_steps",
    "batch_size",
    "memory_slots",
    "beta",
    "encoder_training_s",
    "memory_training_s",
    "training_time_s",
    "model_energy",
    "train_accuracy",
    "validation_accuracy",
    "test_accuracy",
    "checkpoint_sha256",
    "split_sha256",
)


def load_encoder_config(directory, manifest):
    if "config" in manifest:
        settings = manifest["config"].copy()
    else:
        saved = json.loads((directory / "best_tuned_values.txt").read_text())
        if (saved["dataset"], saved["split_sha256"]) != (
            manifest["dataset"],
            manifest["split_sha256"],
        ):
            raise ValueError(
                "The legacy encoder and tuning settings use different splits."
            )
        settings = saved["config"].copy()
        if settings["infer_steps"] != manifest.get(
            "tuning_inference_steps", settings["infer_steps"]
        ):
            raise ValueError(
                "The tuning settings changed after this legacy encoder was trained."
            )
    settings["infer_steps"] = manifest.get("inference_steps", settings["infer_steps"])
    for field in ("seeds", "hidden_widths", "memory_layers"):
        settings[field] = tuple(settings[field])
    return benchmark.BenchmarkConfig(**settings)


def initial_prototypes(params, structure, train, config, seed):
    indices = benchmark._select_per_class(
        train[1], config.prototypes_per_class, np.random.SeedSequence([seed, 3])
    )
    settle, _ = benchmark.inference_functions(structure)
    batch = benchmark._device_batch(train, indices)
    key = jax.random.fold_in(jax.random.PRNGKey(seed), 8)
    initial = settle(params, batch, key, None)
    return jax.block_until_ready(
        {layer: initial.nodes[layer].z_latent for layer in config.memory_layers}
    )


def fit_memory(
    method, variant, params, structure, prototypes, train, config, seed, settle
):
    key = jax.random.fold_in(jax.random.PRNGKey(seed), 4)
    memory, update = benchmark._initialize_layer_memories(
        method, prototypes, config, structure, key, None
    )
    if update is None or variant == "frozen":
        return memory, 0, 0.0

    def train_batch(params, memory, batch, batch_key):
        read_params = (
            benchmark._bind_jku_patterns(params, memory) if method == "jku" else params
        )
        settled = settle(read_params, batch, batch_key, benchmark._buffers(memory))
        return update(memory, params, settled)

    step = jax.jit(train_batch)
    training_s = 0.0
    expected_version = 0
    for epoch in range(1, config.adaptation_epochs + 1):
        for _, _, batch, batch_key in benchmark._adaptation_batches(
            train, config, seed, epoch
        ):
            memory, elapsed = benchmark._timed(step, params, memory, batch, batch_key)
            training_s += elapsed
            expected_version += 1
        print(f"  memory epoch {epoch}/{config.adaptation_epochs}", flush=True)
    if any(int(state.version) != expected_version for state in memory.values()):
        raise RuntimeError(f"{method} failed to commit all of its memory updates.")
    return memory, config.adaptation_epochs, training_s


def evaluate_classifier(
    read_params, structure, memory, datasets, config, seed, settle, energies
):
    accuracies = {
        f"{split}_accuracy": benchmark.evaluate_memory(
            read_params, structure, memory, datasets[split], seed
        )["accuracy"]
        for split in ("train", "validation", "test")
    }
    probe_energy = benchmark._probe(
        read_params,
        memory,
        datasets["validation"],
        config.batch_size,
        settle,
        energies,
        jax.random.fold_in(jax.random.PRNGKey(seed), 6),
    )
    model_energy = float(
        probe_energy[benchmark.LAYERS.index("graph"), benchmark.COMPONENTS.index("pc")]
    )
    if not math.isfinite(model_energy) or not all(
        0 <= value <= 1 for value in accuracies.values()
    ):
        raise FloatingPointError("Invalid classifier comparison metrics.")
    return dict(model_energy=model_energy, **accuracies)


def compare_model(model, params, prototypes, datasets, config, manifest, comparison_id):
    method, variant = MODELS[model]
    seed = manifest["seed"]
    train = datasets["train"]
    structure = benchmark.build_graph(
        train[0].shape[1], train[1].shape[1], config, arm=method, frozen=True
    )
    print(f"Comparing {method}/{variant}", flush=True)
    settle, energies = benchmark.inference_functions(structure)
    memory, memory_epochs, memory_training_s = fit_memory(
        method, variant, params, structure, prototypes, train, config, seed, settle
    )
    read_params = (
        benchmark._bind_jku_patterns(params, memory) if method == "jku" else params
    )
    scores = evaluate_classifier(
        read_params, structure, memory, datasets, config, seed, settle, energies
    )
    encoder_training_s = manifest.get("training_time_s")
    has_table = method not in ("fabricpc", "storkey")
    row = dict(
        comparison_id=comparison_id,
        dataset=manifest["dataset"],
        method=method,
        variant=variant,
        seed=seed,
        encoder_epochs=manifest["epochs"],
        memory_epochs=memory_epochs,
        inference_steps=config.infer_steps,
        batch_size=config.batch_size,
        memory_slots=len(next(iter(prototypes.values()))) if has_table else None,
        beta=config.beta if has_table else None,
        encoder_training_s=encoder_training_s,
        memory_training_s=memory_training_s,
        training_time_s=(
            encoder_training_s + memory_training_s
            if encoder_training_s is not None
            else None
        ),
        checkpoint_sha256=manifest["checkpoint_sha256"],
        split_sha256=manifest["split_sha256"],
        **scores,
    )
    print(
        f"  energy={scores['model_energy']:.6g} | train={scores['train_accuracy']:.2%} "
        f"| validation={scores['validation_accuracy']:.2%} "
        f"| test={scores['test_accuracy']:.2%} | memory fit {memory_training_s:.2f}s",
        flush=True,
    )
    return row


def write_comparison(path, rows):
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        with staged.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        staged.replace(path)


def saved_jku_row(directory, manifest):
    model_dir = directory / "models" / "jku"
    path = model_dir / "jku_metrics.json"
    if not path.is_file():
        return None
    row = json.loads(path.read_text())["comparison"]
    matches_encoder = all(
        row[key] == manifest[key]
        for key in ("dataset", "checkpoint_sha256", "split_sha256", "seed")
    )
    if not matches_encoder or not (model_dir / "jku_checkpoint.npz").is_file():
        raise ValueError("Run jku_training.py to save JKU metrics for this encoder.")
    return row


def run_comparison(directory, models, adaptation_epochs, *, offline):
    manifest_path = directory / "encoder_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Run baseline_mnist_training.py first."
        )
    manifest = json.loads(manifest_path.read_text())
    config = load_encoder_config(directory, manifest)
    jku_row = saved_jku_row(directory, manifest) if "jku" in models else None
    if jku_row is not None:
        config = replace(config, infer_steps=jku_row["inference_steps"])
    if adaptation_epochs is None:
        adaptation_epochs = 1 if config.smoke else config.adaptation_epochs
    config = replace(config, adaptation_epochs=adaptation_epochs)
    datasets, split = load_dataset(
        manifest["dataset"], smoke=config.smoke, download=not offline
    )
    if split != manifest["split_sha256"]:
        raise ValueError(
            "The encoder checkpoint and loaded dataset use different splits."
        )
    train = datasets["train"]
    structure = benchmark.build_graph(train[0].shape[1], train[1].shape[1], config)
    names, tree = benchmark._checkpoint_layout(structure)
    params = benchmark._read_checkpoint(
        directory / "fabricpc.npz", names, tree, manifest["checkpoint_sha256"]
    )
    identity = json.dumps(
        {
            "checkpoint_sha256": manifest["checkpoint_sha256"],
            "split_sha256": split,
            "seed": manifest["seed"],
            "encoder_epochs": manifest["epochs"],
            "encoder_training_s": manifest.get("training_time_s"),
            "config": asdict(config),
            "jax_version": jax.__version__,
            "backend": jax.default_backend(),
            "devices": [device.device_kind for device in jax.local_devices()],
        },
        sort_keys=True,
    )
    comparison_id = hashlib.sha256(identity.encode()).hexdigest()[:16]
    path = directory / "model_comparison.csv"
    with (directory / ".model_comparison.lock").open("a") as lock:
        lock_training_log(lock)
        rows = []
        if path.is_file():
            with path.open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                if reader.fieldnames != list(FIELDS):
                    raise ValueError(f"Unexpected comparison CSV layout in {path}.")
                rows = list(reader)
        completed = {
            (row["method"], row["variant"])
            for row in rows
            if row["comparison_id"] == comparison_id
        }
        if jku_row is not None:
            rows = [
                row
                for row in rows
                if (row["comparison_id"], row["method"], row["variant"])
                != (comparison_id, "jku", "tuned")
            ]
            rows.append(dict(comparison_id=comparison_id, **jku_row))
            write_comparison(path, rows)
            print("Loaded the saved tuned JKU metrics.", flush=True)
        pending = [
            model
            for model in models
            if MODELS[model] not in completed and (model != "jku" or jku_row is None)
        ]
        prototypes = (
            initial_prototypes(params, structure, train, config, manifest["seed"])
            if any(MODELS[model][0] not in ("fabricpc", "storkey") for model in pending)
            else {}
        )
        for model in pending:
            rows.append(
                compare_model(
                    model, params, prototypes, datasets, config, manifest, comparison_id
                )
            )
            write_comparison(path, rows)
    print(f"Saved comparison {comparison_id} in {path}", flush=True)
    if manifest.get("training_time_s") is None:
        print("This encoder checkpoint predates training-time recording.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    run_arguments(parser)
    parser.add_argument("--methods", nargs="+", choices=MODELS, default=tuple(MODELS))
    parser.add_argument("--adaptation-epochs", type=int)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.adaptation_epochs is not None and args.adaptation_epochs < 1:
        parser.error("--adaptation-epochs must be positive.")
    run_comparison(
        run_directory(args),
        tuple(dict.fromkeys(args.methods)),
        args.adaptation_epochs,
        offline=args.offline,
    )


if __name__ == "__main__":
    main()
