"""Tune the JKU lookup table on the baseline encoder's validation split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from itertools import product

import jax
import numpy as np

from fabricpc.hopfield.benchmarks import frozen_energy as benchmark
from fabricpc.hopfield.benchmarks.fabricpc_tuning import _write_json

if __package__:
    from .baseline_mnist_training import lock_training_log
    from .jku_classifier import (
        check_memory_updates,
        initialize_jku,
        jku_training_batches,
        prepare_jku,
    )
    from .run_config import run_arguments, run_directory
    from .tuned_settings import edit_tuned_settings
    from .tuning_ranges import JKU_RANGES, PROTOTYPE_READ_RANGES
else:
    from baseline_mnist_training import lock_training_log
    from jku_classifier import (
        check_memory_updates,
        initialize_jku,
        jku_training_batches,
        prepare_jku,
    )
    from run_config import run_arguments, run_directory
    from tuned_settings import edit_tuned_settings
    from tuning_ranges import JKU_RANGES, PROTOTYPE_READ_RANGES

RANGES = {**PROTOTYPE_READ_RANGES, **JKU_RANGES}
SCHEDULE = (("screen", 3, 5), ("shortlist", 8, 2), ("final", 20, 1))


def candidate_settings(config):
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
    if config.smoke:
        return [reference, {**reference, "retrieval_steps": 2}]
    candidates = [reference]
    for name, values in RANGES.items():
        candidates.extend(
            {**reference, name: value} for value in values if value != reference[name]
        )
    combinations = list(product(*RANGES.values()))
    for index in np.random.default_rng(112).permutation(len(combinations)):
        candidate = dict(zip(RANGES, combinations[index], strict=True))
        if candidate not in candidates:
            candidates.append(candidate)
        if len(candidates) == 20:
            break
    return candidates


def measure_trial(prepared, settings, epochs):
    structure, memory, update = initialize_jku(prepared, settings)
    settle, _ = benchmark.inference_functions(structure)
    loader, key = jku_training_batches(prepared)

    @jax.jit
    def step(params, memory, batch, batch_key):
        read_params = benchmark._bind_jku_patterns(params, memory)
        state = settle(read_params, batch, batch_key, None)
        return update(memory, params, state)

    training_s = 0.0
    for _ in range(epochs):
        for batch in loader:
            key, batch_key = jax.random.split(key)
            batch = jax.block_until_ready(jax.device_put(batch))
            memory, seconds = benchmark._timed(
                step, prepared.params, memory, batch, batch_key
            )
            training_s += seconds
    check_memory_updates(memory, epochs * len(loader))
    read_params = benchmark._bind_jku_patterns(prepared.params, memory)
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


def run_tuning(prepared):
    candidates = candidate_settings(prepared.config)
    schedule = (("smoke", 1, 1),) if prepared.config.smoke else SCHEDULE
    encoder = prepared.encoder_identity()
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
    output = prepared.directory / "models" / "jku" / "tuning" / study_id
    cache = output / "trial_cache"
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    active = list(range(len(candidates)))
    with (output / ".tuning.lock").open("a") as lock:
        lock_training_log(lock)
        for stage, epochs, keep in schedule:
            completed = {}
            for index in active:
                path = cache / f"{stage}-{index}.json"
                if path.is_file():
                    result = json.loads(path.read_text())
                else:
                    try:
                        result = measure_trial(prepared, candidates[index], epochs)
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
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    run_tuning(prepare_jku(run_directory(args), offline=args.offline))


if __name__ == "__main__":
    main()
