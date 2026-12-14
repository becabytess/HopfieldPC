"""Compare trained classifiers on the same dataset splits."""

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
    from .run_config import (
        JKU_PROTOTYPE_SEEDING,
        JKU_TUNING_VARIANT,
        JKU_WARMUP_EPOCHS,
        run_arguments,
        run_directory,
    )
else:
    from baseline_mnist_training import lock_training_log
    from data_loader import load_dataset
    from run_config import (
        JKU_PROTOTYPE_SEEDING,
        JKU_TUNING_VARIANT,
        JKU_WARMUP_EPOCHS,
        run_arguments,
        run_directory,
    )

MODELS = {
    "fabricpc": ("fabricpc", "baseline"),
    "fixed": ("fixed", "frozen"),
    "jku_frozen": ("jku", "frozen"),
    "jku": ("jku", "readout"),
    "jku_all_hidden": ("jku", "hidden_state_attractor"),
    "storkey": ("storkey", "adapted"),
    "ema": ("ema", "adapted"),
    "momentum": ("momentum", "adapted"),
    "kalman": ("kalman", "adapted"),
    "hybrid": ("hybrid", "adapted"),
}
JKU_MODELS = ("jku", "jku_all_hidden")
DEFAULT_MODELS = tuple(model for model in MODELS if model != "jku_frozen")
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
    "initial_checkpoint_sha256",
    "warmup_epochs",
    "tuning_study_id",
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
        initial_checkpoint_sha256=manifest.get("initial_checkpoint_sha256"),
        warmup_epochs=0,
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


def comparison_config(config, adaptation_epochs=None):
    if adaptation_epochs is None:
        adaptation_epochs = 1 if config.smoke else config.adaptation_epochs
    return replace(config, adaptation_epochs=adaptation_epochs)


def comparison_id(manifest, config):
    identity = json.dumps(
        {
            "checkpoint_sha256": manifest["checkpoint_sha256"],
            "initial_checkpoint_sha256": manifest.get("initial_checkpoint_sha256"),
            "split_sha256": manifest["split_sha256"],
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
    return hashlib.sha256(identity.encode()).hexdigest()[:16]


def read_comparison(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames not in (
            list(FIELDS),
            list(FIELDS[:-1]),
            list(FIELDS[:-3]),
        ):
            raise ValueError(f"Unexpected comparison CSV layout in {path}.")
        return list(reader)


def save_comparison_rows(directory, updates):
    path = directory / "model_comparison.csv"
    with (directory / ".model_comparison.lock").open("a") as lock:
        lock_training_log(lock, blocking=True)
        rows = read_comparison(path)
        by_model = {
            (row["comparison_id"], row["method"], row["variant"]): row
            for row in (*rows, *updates)
        }
        write_comparison(path, by_model.values())
    return path


def save_jku_comparison(directory, manifest, row):
    config = comparison_config(load_encoder_config(directory, manifest))
    group = comparison_id(manifest, config)
    return save_comparison_rows(directory, [dict(comparison_id=group, **row)])


def saved_jku_row(directory, manifest, config, variant):
    model_dir = directory / "models" / "jku" / variant
    path = model_dir / "jku_metrics.json"
    if not path.is_file():
        print(
            f"Run jku_{variant}_training.py to add this JKU comparison.",
            flush=True,
        )
        return None
    metrics = json.loads(path.read_text())
    row = metrics["comparison"]
    checkpoint = model_dir / "jku_checkpoint.npz"
    matches_encoder = (
        manifest.get("initial_checkpoint_sha256")
        and all(
            row[key] == manifest[key]
            for key in ("dataset", "initial_checkpoint_sha256", "split_sha256", "seed")
        )
        and row["variant"] == variant
        and row["warmup_epochs"] == JKU_WARMUP_EPOCHS
        and metrics.get("prototype_seeding") == JKU_PROTOTYPE_SEEDING
        and metrics.get("tuning_variant") == JKU_TUNING_VARIANT
        and row.get("tuning_study_id") == metrics["study_id"]
        and metrics.get("baseline_config") == manifest["config"]
        and row["inference_steps"] == config.infer_steps
    )
    if not matches_encoder or not checkpoint.is_file():
        raise ValueError(
            f"Run jku_{variant}_training.py to compare with the current baseline."
        )
    with np.load(checkpoint, allow_pickle=False) as arrays:
        if benchmark._fingerprint(arrays.values()) != row["checkpoint_sha256"]:
            raise ValueError(f"JKU checkpoint does not match the metrics in {path}.")
    return row


def run_comparison(directory, models, adaptation_epochs, *, offline):
    manifest_path = directory / "encoder_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Run baseline_mnist_training.py first."
        )
    manifest = json.loads(manifest_path.read_text())
    config = load_encoder_config(directory, manifest)
    config = comparison_config(config, adaptation_epochs)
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
    group = comparison_id(manifest, config)
    path = directory / "model_comparison.csv"
    completed = {
        (row["method"], row["variant"])
        for row in read_comparison(path)
        if row["comparison_id"] == group
    }
    jku_rows = []
    for model in models:
        if model in JKU_MODELS:
            row = saved_jku_row(directory, manifest, config, MODELS[model][1])
            if row is not None:
                jku_rows.append(dict(comparison_id=group, **row))
    if jku_rows:
        save_comparison_rows(directory, jku_rows)
        for row in jku_rows:
            print(f"Loaded saved JKU metrics for {row['variant']}.", flush=True)

    pending = [
        model
        for model in models
        if MODELS[model] not in completed and model not in JKU_MODELS
    ]
    prototypes = (
        initial_prototypes(params, structure, train, config, manifest["seed"])
        if any(MODELS[model][0] not in ("fabricpc", "storkey") for model in pending)
        else {}
    )
    for model in pending:
        row = compare_model(
            model, params, prototypes, datasets, config, manifest, group
        )
        save_comparison_rows(directory, [row])
    if completed or jku_rows or pending:
        print(f"Saved comparison {group} in {path}", flush=True)
    if manifest.get("training_time_s") is None:
        print("This encoder checkpoint predates training-time recording.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    run_arguments(parser)
    parser.add_argument("--methods", nargs="+", choices=MODELS, default=DEFAULT_MODELS)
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
