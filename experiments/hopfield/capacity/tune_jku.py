"""Tune the JKU hidden-state attractor on the baseline validation split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from itertools import product

import jax

from fabricpc.hopfield.benchmarks import frozen_energy as benchmark
from fabricpc.hopfield.benchmarks.fabricpc_tuning import _write_json

if __package__:
    from .baseline_mnist_training import encoder_training_batches, lock_training_log
    from .jku_classifier import (
        check_memory_updates,
        encoder_optimizer,
        fit_epoch,
        initialize_jku,
        make_joint_step,
        prepare_jku,
        tune_warmup,
    )
    from .run_config import JKU_TUNING_VARIANT, run_arguments, run_directory
    from .tuned_settings import edit_tuned_settings
    from .tuning_ranges import JKU_RANGES, PROTOTYPE_READ_RANGES
else:
    from baseline_mnist_training import encoder_training_batches, lock_training_log
    from jku_classifier import (
        check_memory_updates,
        encoder_optimizer,
        fit_epoch,
        initialize_jku,
        make_joint_step,
        prepare_jku,
        tune_warmup,
    )
    from run_config import JKU_TUNING_VARIANT, run_arguments, run_directory
    from tuned_settings import edit_tuned_settings
    from tuning_ranges import JKU_RANGES, PROTOTYPE_READ_RANGES

RANGES = {**PROTOTYPE_READ_RANGES, **JKU_RANGES}
GRID_AXES = ("beta", "retrieval_steps", "lookup_weight_decay")
SCHEDULE = (("screen", 3, 5), ("shortlist", 8, 2), ("final", 20, 1))


def candidate_settings(config, *, full_grid=False):
    reference = {
        "beta": 2.0,
        "memory_strength": 0.25,
        "retrieval_steps": 1,
        "lookup_learning_rate": config.learning_rate,
        "lookup_weight_decay": config.weight_decay,
    }
    reference = {
        name: min(values, key=lambda value: abs(value - reference[name]))
        for name, values in RANGES.items()
    }
    if config.smoke and not full_grid:
        return [reference, {**reference, "retrieval_steps": 2}]
    axes = tuple(RANGES) if full_grid else GRID_AXES
    candidates = [
        {**reference, **dict(zip(axes, values, strict=True))}
        for values in product(*(RANGES[name] for name in axes))
    ]
    for name, values in RANGES.items():
        if name in axes:
            continue
        candidates.extend(
            {**reference, name: value} for value in values if value != reference[name]
        )
    return [
        reference,
        *(candidate for candidate in candidates if candidate != reference),
    ]


def measure_trial(prepared, warmup, settings, epochs):
    (params, opt_state), key, loader_rng, prototypes = warmup
    structure, memory, update = initialize_jku(prepared, settings, prototypes)
    loader, _ = encoder_training_batches(
        prepared.datasets["train"], prepared.config, prepared.seed
    )
    loader.rng.bit_generator.state = loader_rng
    step = make_joint_step(
        prepared.backbone,
        structure,
        encoder_optimizer(prepared),
        update,
        with_progress=False,
    )
    state = (params, opt_state, memory)
    training_s = 0.0
    for _ in range(epochs):
        state, key, seconds = fit_epoch(state, step, loader, key)
        training_s += seconds
    params, _, memory = state
    check_memory_updates(memory, epochs * len(loader))
    read_params = benchmark._bind_jku_patterns(params, memory)
    scores = benchmark.evaluate_memory(
        read_params, structure, memory, prepared.datasets["validation"], prepared.seed
    )
    accuracy, loss = scores["accuracy"], scores["cross_entropy"]
    if not 0 <= accuracy <= 1 or not math.isfinite(loss):
        raise FloatingPointError("Nonfinite JKU validation metrics.")
    return {
        "validation_accuracy": accuracy,
        "validation_cross_entropy": loss,
        "training_time_s": training_s,
        "status": "ok",
    }


def run_tuning(prepared, *, full_grid=False):
    if prepared.variant != JKU_TUNING_VARIANT:
        raise ValueError("JKU tuning uses the hidden-state attractor variant.")
    candidates = candidate_settings(prepared.config, full_grid=full_grid)
    schedule = (("smoke", 1, 1),) if prepared.config.smoke else SCHEDULE
    encoder = prepared.tuning_identity()
    study = {
        "encoder": encoder,
        "candidates": candidates,
        "schedule": schedule,
        "jax_version": jax.__version__,
        "devices": [device.device_kind for device in jax.local_devices()],
    }
    study_id = hashlib.sha256(json.dumps(study, sort_keys=True).encode()).hexdigest()[
        :16
    ]
    output = prepared.output / "tuning" / study_id
    cache = output / "trial_cache"
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    active = list(range(len(candidates)))
    warmup = None
    with (output / ".tuning.lock").open("a") as lock:
        lock_training_log(lock)
        for stage, epochs, keep in schedule:
            completed = {}
            for index in active:
                path = cache / f"{stage}-{index}.json"
                if path.is_file():
                    result = json.loads(path.read_text())
                else:
                    if warmup is None:
                        warmup = tune_warmup(prepared)
                    try:
                        result = measure_trial(
                            prepared, warmup, candidates[index], epochs
                        )
                    except FloatingPointError as exc:
                        result = {"status": "invalid", "reason": str(exc)}
                    _write_json(path, result)
                rows.append(
                    dict(
                        stage=stage,
                        candidate=index,
                        epochs=epochs,
                        **candidates[index],
                        **result,
                    )
                )
                if result["status"] == "ok":
                    completed[index] = result
                    progress = (
                        f"validation accuracy {result['validation_accuracy']:.2%}"
                    )
                else:
                    progress = result["reason"]
                print(
                    f"{stage} | candidate {index + 1}/{len(candidates)} | {progress}",
                    flush=True,
                )
            active = sorted(
                completed,
                key=lambda index: (
                    -completed[index]["validation_accuracy"],
                    completed[index]["validation_cross_entropy"],
                    index,
                ),
            )[:keep]
            if not active:
                raise RuntimeError(
                    f"No finite JKU candidates finished the {stage} stage."
                )

        winner = active[0]
        selection = {
            "study_id": study_id,
            "encoder": encoder,
            "settings": candidates[winner],
            "validation_accuracy": completed[winner]["validation_accuracy"],
            "validation_cross_entropy": completed[winner]["validation_cross_entropy"],
        }
        fields = (
            "stage",
            "candidate",
            "epochs",
            *RANGES,
            "validation_accuracy",
            "validation_cross_entropy",
            "training_time_s",
            "status",
            "reason",
        )
        with (output / "tuning_trials.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        _write_json(
            output / "tuning_summary.json", {"study": study, "winner": selection}
        )
        path = prepared.directory / "best_tuned_values.txt"
        with edit_tuned_settings(path) as saved:
            selections = saved.setdefault("models", {}).setdefault("jku", [])
            if not any(record["study_id"] == study_id for record in selections):
                selections.append(selection)
        print(f"Selected JKU study {study_id} in {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    run_arguments(parser)
    parser.add_argument(
        "--variant", choices=(JKU_TUNING_VARIANT,), default=JKU_TUNING_VARIANT
    )
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--full-grid", action="store_true", help="Cross all five JKU settings."
    )
    args = parser.parse_args()
    run_tuning(
        prepare_jku(run_directory(args), variant=args.variant, offline=args.offline),
        full_grid=args.full_grid,
    )


if __name__ == "__main__":
    main()
