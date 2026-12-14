"""Train and save a tuned JKU classifier independently of the recall sweep."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime

import jax

from fabricpc.core.energy import graph_energy
from fabricpc.graph_initialization.state_initializer import initialize_graph_state
from fabricpc.hopfield.benchmarks import frozen_energy as benchmark
from fabricpc.hopfield.benchmarks.fabricpc_tuning import _write_json
from fabricpc.training.metrics import accuracy
from fabricpc.training.trainer import build_clamps, grad_denominator
from fabricpc.utils.dashboarding.inference_tracking import run_inference_with_history

if __package__:
    from .baseline_mnist_training import (
        LAYERS,
        lock_training_log,
        make_validation_accuracy,
        train_with_progress,
    )
    from .compare_models import evaluate_classifier
    from .jku_classifier import (
        check_memory_updates,
        initialize_jku,
        jku_training_batches,
        prepare_jku,
    )
    from .run_config import run_arguments, run_directory
else:
    from baseline_mnist_training import (
        LAYERS,
        lock_training_log,
        make_validation_accuracy,
        train_with_progress,
    )
    from compare_models import evaluate_classifier
    from jku_classifier import (
        check_memory_updates,
        initialize_jku,
        jku_training_batches,
        prepare_jku,
    )
    from run_config import run_arguments, run_directory

FINAL_JKU_EPOCHS = 20


def selected_jku_settings(prepared):
    saved = json.loads((prepared.directory / "best_tuned_values.txt").read_text())
    encoder = prepared.encoder_identity()
    for selection in reversed(saved.get("models", {}).get("jku", [])):
        if selection["encoder"] == encoder:
            return selection
    raise ValueError("Run tune_jku.py to select settings for this encoder checkpoint.")


def train_jku(prepared, selection, epochs):
    config = prepared.config
    structure, memory, update = initialize_jku(prepared, selection["settings"])
    loader, key = jku_training_batches(prepared)
    validation = make_validation_accuracy(
        prepared.datasets["validation"],
        structure,
        config.batch_size,
        jax.random.fold_in(jax.random.PRNGKey(prepared.seed), 10),
    )

    def measure_validation(memory):
        return validation(benchmark._bind_jku_patterns(prepared.params, memory))

    @jax.jit
    def step(memory, batch, batch_key):
        read_params = benchmark._bind_jku_patterns(prepared.params, memory)
        clamps = build_clamps(batch, structure, clamp_target=True)
        initial = initialize_graph_state(
            structure, batch["x"].shape[0], batch_key, clamps, params=read_params
        )
        settled, history = run_inference_with_history(
            read_params, initial, clamps, structure
        )
        energy = graph_energy(settled, structure) / grad_denominator(structure, clamps)
        correct, weights = accuracy.fn(settled, batch, structure)
        return (
            update(memory, prepared.params, settled),
            energy,
            tuple(history[layer]["energy"] for layer in LAYERS),
            correct.sum() / weights.sum(),
        )

    output = prepared.directory / "models" / "jku"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "jku_training_log.txt").open("a", encoding="utf-8") as log:
        lock_training_log(log)
        if log.tell():
            log.write("\n")
        log.write(
            f"run_started={datetime.now(UTC).isoformat()} study_id={selection['study_id']} "
            f"inference_steps={config.infer_steps} retrieval_steps={selection['settings']['retrieval_steps']} "
            f"seed={prepared.seed} epochs={epochs}\n"
        )
        log.flush()
        memory, training_s = train_with_progress(
            memory, step, loader, measure_validation, config, epochs, key, log
        )
        check_memory_updates(memory, epochs * len(loader))
        read_params = benchmark._bind_jku_patterns(prepared.params, memory)
        settle, energies = benchmark.inference_functions(structure)
        scores = evaluate_classifier(
            read_params,
            structure,
            memory,
            prepared.datasets,
            config,
            prepared.seed,
            settle,
            energies,
        )
        _, checkpoint_hash = benchmark._checkpoint(
            read_params, output / "jku_checkpoint.npz"
        )

        encoder_training_s = prepared.manifest.get("training_time_s")
        _write_json(
            output / "jku_metrics.json",
            {
                "study_id": selection["study_id"],
                "settings": selection["settings"],
                "jku_checkpoint_sha256": checkpoint_hash,
                "comparison": dict(
                    dataset=prepared.manifest["dataset"],
                    method="jku",
                    variant="tuned",
                    seed=prepared.seed,
                    encoder_epochs=prepared.manifest["epochs"],
                    memory_epochs=epochs,
                    inference_steps=config.infer_steps,
                    batch_size=config.batch_size,
                    memory_slots=len(prepared.prototypes["hidden2"]),
                    beta=selection["settings"]["beta"],
                    encoder_training_s=encoder_training_s,
                    memory_training_s=training_s,
                    training_time_s=(
                        encoder_training_s + training_s
                        if encoder_training_s is not None
                        else None
                    ),
                    checkpoint_sha256=prepared.manifest["checkpoint_sha256"],
                    split_sha256=prepared.manifest["split_sha256"],
                    **scores,
                ),
            },
        )
        print(
            f"Test accuracy {scores['test_accuracy']:.2%} | JKU training {training_s:.2f}s. "
            f"Saved JKU to {output}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    run_arguments(parser)
    parser.add_argument("--epochs", type=int, help="Override the JKU training budget.")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive.")
    prepared = prepare_jku(run_directory(args), offline=args.offline)
    default_epochs = 1 if prepared.config.smoke else FINAL_JKU_EPOCHS
    epochs = default_epochs if args.epochs is None else args.epochs
    train_jku(prepared, selected_jku_settings(prepared), epochs)


if __name__ == "__main__":
    main()
