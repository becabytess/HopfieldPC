"""Train the tuned FabricPC encoder and log epoch and inference metrics."""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict
from datetime import UTC, datetime
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax

from fabricpc.core.inference import run_inference
from fabricpc.graph_initialization import initialize_params
from fabricpc.graph_initialization.state_initializer import initialize_graph_state
from fabricpc.hopfield.benchmarks.fabricpc_tuning import _write_json
from fabricpc.hopfield.benchmarks.frozen_energy import (
    BenchmarkConfig,
    PretrainingBatches,
    _batches,
    _checkpoint,
    _fingerprint,
    _timed,
    build_graph,
)
from fabricpc.training import evaluate
from fabricpc.training.metrics import accuracy
from fabricpc.training.trainer import build_clamps
from fabricpc.utils.dashboarding.inference_tracking import train_step_with_history

if __package__:
    from .data_loader import dataset_arguments, load_dataset
    from .run_config import (
        FULL_TRAINING_EPOCHS,
        PROGRESS_BATCH_INTERVAL,
        SMOKE_TRAINING_EPOCHS,
        inference_steps,
        run_arguments,
        run_directory,
    )
else:
    from data_loader import dataset_arguments, load_dataset
    from run_config import (
        FULL_TRAINING_EPOCHS,
        PROGRESS_BATCH_INTERVAL,
        SMOKE_TRAINING_EPOCHS,
        inference_steps,
        run_arguments,
        run_directory,
    )

LAYERS = ("pixels", "hidden1", "hidden2", "class")


def frozen_features(params, structure, data, seed, batch_size, *, layer="hidden2"):
    @jax.jit
    def encode(x, key):
        clamps = {"pixels": x}
        initial = initialize_graph_state(
            structure, x.shape[0], key, clamps, params=params
        )
        settled = run_inference(params, initial, clamps, structure)
        return settled.nodes[layer].z_latent

    features = []
    for index, rows in enumerate(_batches(np.arange(len(data[0])), batch_size)):
        key = jax.random.fold_in(jax.random.PRNGKey(seed), index)
        features.append(np.asarray(encode(data[0][rows], key)))
    return np.concatenate(features)


def evaluation_batches(data, batch_size):
    x, y = data
    for rows in _batches(np.arange(len(x)), batch_size):
        yield {"x": x[rows], "y": y[rows]}


def make_validation_accuracy(data, structure, batch_size, key):
    batches = tuple(
        (jax.device_put(batch), jax.random.fold_in(key, index))
        for index, batch in enumerate(evaluation_batches(data, batch_size))
    )

    @jax.jit
    def batch_counts(params, batch, batch_key):
        clamps = build_clamps(batch, structure, clamp_target=False)
        initial = initialize_graph_state(
            structure, batch["x"].shape[0], batch_key, clamps, params=params
        )
        settled = run_inference(params, initial, clamps, structure)
        correct, weights = accuracy.fn(settled, batch, structure)
        return jnp.stack((correct.sum(), weights.sum()))

    def measure(params):
        counts = jnp.stack(
            [batch_counts(params, batch, batch_key) for batch, batch_key in batches]
        ).sum(axis=0)
        return float(counts[0] / counts[1])

    return measure


def lock_training_log(log, *, blocking=False):
    """Serialize writes to a shared run file."""
    try:
        if os.name == "nt":
            from msvcrt import LK_LOCK, LK_NBLCK, locking

            log.seek(0)
            locking(log.fileno(), LK_LOCK if blocking else LK_NBLCK, 1)
        else:
            from fcntl import LOCK_EX, LOCK_NB, flock

            flock(log.fileno(), LOCK_EX if blocking else LOCK_EX | LOCK_NB)
    except OSError as exc:
        raise RuntimeError(f"Could not lock {log.name}: {exc}") from exc
    log.seek(0, os.SEEK_END)


def encoder_training_batches(data, config, seed):
    loader = PretrainingBatches(
        data, config.batch_size, np.random.SeedSequence([seed, 1])
    )
    return loader, jax.random.fold_in(jax.random.PRNGKey(seed), 2)


def make_encoder_step(structure, optimizer):
    train_step = partial(
        train_step_with_history,
        structure=structure,
        optimizer=optimizer,
    )

    @jax.jit
    def step(state, batch, batch_key):
        params, opt_state = state
        params, opt_state, energy, settled, history = train_step(
            params, opt_state, batch, rng_key=batch_key
        )
        correct, weights = accuracy.fn(settled, batch, structure)
        return (
            (params, opt_state),
            energy,
            tuple(history[layer]["energy"] for layer in LAYERS),
            correct.sum() / weights.sum(),
        )

    return step


def train_encoder(
    data, validation, config, structure, epochs, seed, log, *, initial_params=None
):
    key = jax.random.PRNGKey(seed)
    if initial_params is None:
        initial_params = initialize_params(structure, key)
    optimizer = optax.adamw(config.learning_rate, weight_decay=config.weight_decay)
    opt_state = optimizer.init(initial_params)
    measure_validation = make_validation_accuracy(
        validation, structure, config.batch_size, jax.random.fold_in(key, 10)
    )
    loader, key = encoder_training_batches(data, config, seed)
    (params, _), training_s, _ = train_with_progress(
        (initial_params, opt_state),
        make_encoder_step(structure, optimizer),
        loader,
        lambda state: measure_validation(state[0]),
        config,
        epochs,
        key,
        log,
    )
    return params, training_s


def train_with_progress(
    state,
    step,
    loader,
    measure_validation,
    config,
    epochs,
    key,
    log,
    *,
    start_epoch=1,
    end_epoch=None,
):
    batch_total = len(loader)
    training_s = 0.0
    stop = epochs if end_epoch is None else end_epoch
    for epoch in range(start_epoch, stop + 1):
        epoch_header = f"epoch={epoch}/{epochs}"
        log.write(epoch_header + "\n")
        log.flush()
        print(epoch_header, flush=True)
        energy_sum = accuracy_sum = 0.0
        sample_count = 0
        log_details = epoch == 1 or epoch % 2 == 0
        for batch_index, batch in enumerate(loader, start=1):
            key, batch_key = jax.random.split(key)
            batch = jax.block_until_ready(jax.device_put(batch))
            result, elapsed = _timed(step, state, batch, batch_key)
            training_s += elapsed
            state, energy, layer_energies, batch_accuracy = result
            energy, layer_energies, batch_accuracy = jax.device_get(
                (energy, layer_energies, batch_accuracy)
            )
            if not (
                np.isfinite(energy)
                and np.isfinite(layer_energies).all()
                and np.isfinite(batch_accuracy)
            ):
                raise FloatingPointError(
                    f"Nonfinite metrics at epoch {epoch}, batch {batch_index}"
                )
            batch_size = len(batch["x"])
            energy_sum += float(energy) * batch_size
            accuracy_sum += float(batch_accuracy) * batch_size
            sample_count += batch_size
            endpoint = batch_index in (1, batch_total)
            if not endpoint and batch_index % PROGRESS_BATCH_INTERVAL != 0:
                continue
            batch_header = f"batch={batch_index}/{batch_total}"
            batch_metrics = (
                f"batch_energy={energy:.9g} train_accuracy={batch_accuracy:.9g}"
            )
            print(f"  {batch_header} {batch_metrics}", flush=True)
            if log_details and endpoint:
                log.write(f"  {batch_header}\n")
                for index in range(config.infer_steps):
                    log.write(f"    inference_step={index + 1}/{config.infer_steps}\n")
                    log.writelines(
                        f"      layer={layer} energy={energies[index]:.9g}\n"
                        for layer, energies in zip(LAYERS, layer_energies, strict=True)
                    )
                log.write(f"    {batch_metrics}\n")
                log.flush()
        validation_accuracy = measure_validation(state)
        if not math.isfinite(validation_accuracy):
            raise FloatingPointError(f"Nonfinite validation accuracy at epoch {epoch}")
        summary = (
            f"epoch_energy={energy_sum / sample_count:.9g} "
            f"train_accuracy={accuracy_sum / sample_count:.9g} "
            f"validation_accuracy={validation_accuracy:.9g}"
        )
        log.write(f"  summary {summary}\n")
        log.flush()
        print(f"  summary {summary}", flush=True)
    return state, training_s, key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    dataset_arguments(parser)
    run_arguments(parser)
    parser.add_argument("--epochs", type=int, help="Override the training budget.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if (args.epochs is not None and args.epochs < 1) or args.seed < 0:
        parser.error("--epochs must be positive and --seed must be nonnegative")

    directory = run_directory(args)
    settings_file = directory / "best_tuned_values.txt"
    if not settings_file.is_file():
        parser.error(f"Run tune_fabricpc first. Missing {settings_file}.")
    saved = json.loads(settings_file.read_text())
    settings = saved["config"]
    for field in ("seeds", "hidden_widths", "memory_layers"):
        settings[field] = tuple(settings[field])
    tuning_infer_steps = settings["infer_steps"]
    settings["infer_steps"] = inference_steps(settings["smoke"])
    config = BenchmarkConfig(**settings)
    default_epochs = SMOKE_TRAINING_EPOCHS if config.smoke else FULL_TRAINING_EPOCHS
    epochs = default_epochs if args.epochs is None else args.epochs
    datasets, split = load_dataset(
        args.dataset, smoke=config.smoke, download=not args.offline
    )
    if (saved["dataset"], saved["split_sha256"]) != (args.dataset, split):
        raise ValueError(
            "Saved tuning settings belong to a different dataset or split."
        )
    train = datasets["train"]
    structure = build_graph(train[0].shape[1], train[1].shape[1], config)
    with (directory / "baselin_training_log.txt").open("a", encoding="utf-8") as log:
        lock_training_log(log)
        if log.tell():
            log.write("\n")
        log.write(
            f"run_started={datetime.now(UTC).isoformat()} "
            f"inference_steps={config.infer_steps} tuning_inference_steps={tuning_infer_steps} "
            f"seed={args.seed} epochs={epochs}\n"
        )
        log.flush()
        if tuning_infer_steps != config.infer_steps:
            print(
                f"Using {config.infer_steps} inference steps with hyperparameters "
                f"selected at {tuning_infer_steps} steps.",
                flush=True,
            )
        initial_params = initialize_params(structure, jax.random.PRNGKey(args.seed))
        params, training_s = train_encoder(
            train,
            datasets["validation"],
            config,
            structure,
            epochs,
            args.seed,
            log,
            initial_params=initial_params,
        )
        _, initial_hash = _checkpoint(
            initial_params, directory / "fabricpc_initial.npz"
        )
        params, checkpoint_hash = _checkpoint(params, directory / "fabricpc.npz")
        features = frozen_features(
            params, structure, train, args.seed, config.batch_size
        )
        if not np.isfinite(features).all():
            raise FloatingPointError("Nonfinite encoder features.")
        np.save(directory / "encoder_features.npy", features, allow_pickle=False)
        test = datasets["test"]
        scores = evaluate(
            params,
            structure,
            evaluation_batches(test, config.batch_size),
            {},
            jax.random.fold_in(jax.random.PRNGKey(args.seed), 9),
        )
        report = {name: float(value) for name, value in scores.items()}
        if not all(math.isfinite(value) for value in report.values()):
            raise FloatingPointError("Nonfinite test metrics.")
        _write_json(
            directory / "encoder_manifest.json",
            {
                "dataset": args.dataset,
                "split_sha256": split,
                "checkpoint_sha256": checkpoint_hash,
                "initial_checkpoint_sha256": initial_hash,
                "features_sha256": _fingerprint([features]),
                "shape": list(features.shape),
                "seed": args.seed,
                "epochs": epochs,
                "config": asdict(config),
                "training_time_s": training_s,
                "inference_steps": config.infer_steps,
                "tuning_inference_steps": tuning_infer_steps,
                "test": report,
            },
        )
        print(f"Test accuracy {report['accuracy']:.2%}. Saved encoder to {directory}")


if __name__ == "__main__":
    main()
