"""Train a JKU classifier from the same initial weights as FabricPC."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime

import jax

from fabricpc.hopfield.benchmarks import frozen_energy as benchmark
from fabricpc.hopfield.benchmarks.fabricpc_tuning import _write_json

if __package__:
    from .baseline_mnist_training import (
        encoder_training_batches,
        lock_training_log,
        make_encoder_step,
        make_validation_accuracy,
        train_with_progress,
    )
    from .compare_models import evaluate_classifier, save_jku_comparison
    from .jku_classifier import (
        check_memory_updates,
        encoder_optimizer,
        initialize_jku,
        make_joint_step,
        prepare_jku,
        warmup_prototypes,
    )
    from .run_config import (
        JKU_PROTOTYPE_SEEDING,
        JKU_VARIANTS,
        JKU_WARMUP_EPOCHS,
        run_arguments,
        run_directory,
    )
else:
    from baseline_mnist_training import (
        encoder_training_batches,
        lock_training_log,
        make_encoder_step,
        make_validation_accuracy,
        train_with_progress,
    )
    from compare_models import evaluate_classifier, save_jku_comparison
    from jku_classifier import (
        check_memory_updates,
        encoder_optimizer,
        initialize_jku,
        make_joint_step,
        prepare_jku,
        warmup_prototypes,
    )
    from run_config import (
        JKU_PROTOTYPE_SEEDING,
        JKU_VARIANTS,
        JKU_WARMUP_EPOCHS,
        run_arguments,
        run_directory,
    )


def selected_jku_settings(prepared):
    saved = json.loads((prepared.directory / "best_tuned_values.txt").read_text())
    encoder = prepared.tuning_identity()
    for selection in reversed(saved.get("models", {}).get("jku", [])):
        if selection["encoder"] == encoder:
            return selection
    raise ValueError(
        "Run tune_jku.py to select hidden-state attractor settings for these initial weights."
    )


def train_jku(prepared, selection, epochs):
    config = prepared.config
    optimizer = encoder_optimizer(prepared)
    state = prepared.initial_params, optimizer.init(prepared.initial_params)
    loader, key = encoder_training_batches(
        prepared.datasets["train"], config, prepared.seed
    )
    validation_data = prepared.datasets["validation"]
    validation_key = jax.random.fold_in(jax.random.PRNGKey(prepared.seed), 10)
    warmup_validation = make_validation_accuracy(
        validation_data, prepared.backbone, config.batch_size, validation_key
    )
    warmup_epochs = JKU_WARMUP_EPOCHS
    output = prepared.output
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / "jku_training_log.txt"
    with log_path.open("a", encoding="utf-8") as log:
        lock_training_log(log)
        if log.tell():
            log.write("\n")
        log.write(
            f"run_started={datetime.now(UTC).isoformat()} study_id={selection['study_id']} "
            f"variant={prepared.variant} warmup_epochs={warmup_epochs} "
            f"inference_steps={config.infer_steps} retrieval_steps={selection['settings']['retrieval_steps']} "
            f"seed={prepared.seed} epochs={epochs}\n"
        )
        log.flush()
        print(f"JKU training log {log_path}", flush=True)
        print(f"FabricPC warm-up | epochs={warmup_epochs}", flush=True)
        state, warmup_s, key = train_with_progress(
            state,
            make_encoder_step(prepared.backbone, optimizer),
            loader,
            lambda state: warmup_validation(state[0]),
            config,
            epochs,
            key,
            log,
            end_epoch=warmup_epochs,
        )
        params, opt_state = state
        warmup_arrays, _ = benchmark._checkpoint_arrays(params)
        warmup_hash = benchmark._fingerprint(warmup_arrays.values())
        prototypes = warmup_prototypes(prepared, params)
        structure, memory, update = initialize_jku(
            prepared, selection["settings"], prototypes
        )
        validation = make_validation_accuracy(
            validation_data, structure, config.batch_size, validation_key
        )

        def measure_validation(state):
            return validation(benchmark._bind_jku_patterns(state[0], state[2]))

        message = (
            f"memory_enabled_epoch={warmup_epochs + 1} "
            f"memory_layers={','.join(config.memory_layers)} "
            f"prototype_seeding={JKU_PROTOTYPE_SEEDING} "
            f"prototypes_per_layer={len(next(iter(prototypes.values())))}"
        )
        log.write(message + "\n")
        log.flush()
        print(message, flush=True)
        step = make_joint_step(
            prepared.backbone, structure, optimizer, update, with_progress=True
        )
        (params, _, memory), joint_s, _ = train_with_progress(
            (params, opt_state, memory),
            step,
            loader,
            measure_validation,
            config,
            epochs,
            key,
            log,
            start_epoch=warmup_epochs + 1,
        )
        memory_epochs = epochs - warmup_epochs
        check_memory_updates(memory, memory_epochs * len(loader))
        read_params = benchmark._bind_jku_patterns(params, memory)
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
        training_s = warmup_s + joint_s
        row = dict(
            dataset=prepared.manifest["dataset"],
            method="jku",
            variant=prepared.variant,
            seed=prepared.seed,
            encoder_epochs=epochs,
            memory_epochs=memory_epochs,
            inference_steps=config.infer_steps,
            batch_size=config.batch_size,
            memory_slots=sum(len(table) for table in prototypes.values()),
            beta=selection["settings"]["beta"],
            encoder_training_s=None,
            memory_training_s=None,
            training_time_s=training_s,
            checkpoint_sha256=checkpoint_hash,
            split_sha256=prepared.manifest["split_sha256"],
            initial_checkpoint_sha256=prepared.manifest["initial_checkpoint_sha256"],
            warmup_epochs=warmup_epochs,
            tuning_study_id=selection["study_id"],
            **scores,
        )
        _write_json(
            output / "jku_metrics.json",
            {
                "study_id": selection["study_id"],
                "tuning_variant": selection["encoder"]["variant"],
                "settings": selection["settings"],
                "baseline_config": prepared.manifest["config"],
                "memory_layers": list(config.memory_layers),
                "prototype_seeding": JKU_PROTOTYPE_SEEDING,
                "initial_checkpoint_sha256": prepared.manifest[
                    "initial_checkpoint_sha256"
                ],
                "warmup_checkpoint_sha256": warmup_hash,
                "jku_checkpoint_sha256": checkpoint_hash,
                "warmup_training_s": warmup_s,
                "joint_training_s": joint_s,
                "comparison": row,
            },
        )
        comparison = save_jku_comparison(prepared.directory, prepared.manifest, row)
        print(f"Saved {prepared.variant} comparison to {comparison}", flush=True)
        print(
            f"Test accuracy {scores['test_accuracy']:.2%} | JKU training {training_s:.2f}s. "
            f"Saved JKU to {output}",
            flush=True,
        )


def main(*, variant=None):
    description = (
        __doc__ if variant is None else f"Train the JKU {variant.replace('_', ' ')}."
    )
    parser = argparse.ArgumentParser(description=description)
    run_arguments(parser)
    if variant is None:
        parser.add_argument("--variant", choices=JKU_VARIANTS, default="readout")
    parser.add_argument(
        "--epochs", type=int, help="Override the saved baseline epoch count."
    )
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive.")
    prepared = prepare_jku(
        run_directory(args), variant=variant or args.variant, offline=args.offline
    )
    epochs = prepared.manifest["epochs"] if args.epochs is None else args.epochs
    if epochs <= JKU_WARMUP_EPOCHS:
        parser.error(
            f"Training needs at least {JKU_WARMUP_EPOCHS + 1} epochs to activate JKU."
        )
    train_jku(prepared, selected_jku_settings(prepared), epochs)


if __name__ == "__main__":
    main()
