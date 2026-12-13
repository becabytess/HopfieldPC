"""Paired, validation-only tuning of the shared FabricPC checkpoint."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import jax
import numpy as np

from fabricpc.hopfield.benchmarks.frozen_energy import (
    _batches,
    _fingerprint,
    _validate_data,
    build_graph,
    train_fabricpc,
)
from fabricpc.training import evaluate

FULL_SEARCH = {
    "batch_size": (16, 32, 64),
    "learning_rate": (0.0001, 0.001, 0.01),
    "eta_infer": (0.025, 0.05, 0.1),
    "hidden_activation": ("sigmoid", "tanh", "relu"),
}
SMOKE_SEARCH = {
    "batch_size": FULL_SEARCH["batch_size"],
    "learning_rate": (0.001,),
    "eta_infer": (0.05,),
    "hidden_activation": ("sigmoid", "tanh", "relu"),
}


def tuning_plan(config):
    """Return search ranges and the paired budgets used to rank candidates."""
    seeds = config.seeds
    if config.smoke:
        return SMOKE_SEARCH, [{"name": "smoke", "epochs": 1, "seeds": seeds, "keep": 1}]
    return FULL_SEARCH, [
        {
            "name": "screen",
            "epochs": min(3, config.pretrain_epochs),
            "seeds": seeds[:1],
            "keep": 12,
        },
        {
            "name": "shortlist",
            "epochs": min(8, config.pretrain_epochs),
            "seeds": seeds[:2],
            "keep": 4,
        },
        {"name": "final", "epochs": config.pretrain_epochs, "seeds": seeds, "keep": 1},
    ]


def _study(config, train_data, validation_data, ranges=None):
    defaults, stages = tuning_plan(config)
    if ranges is None:
        ranges = defaults
    base_config = asdict(config)
    # Plain FabricPC tuning does not use the placement of associative memory.
    base_config.pop("memory_layers")
    return json.loads(
        json.dumps(
            {
                "version": 1,
                "base_config": base_config,
                "ranges": ranges,
                "stages": stages,
                "train_count": len(train_data[0]),
                "validation_count": len(validation_data[0]),
                "train_sha256": _fingerprint(train_data),
                "validation_sha256": _fingerprint(validation_data),
                "validation_batch_size": 200,
                "selection_metric": "mean_validation_accuracy",
                "tie_breaker": "mean_validation_cross_entropy",
            }
        )
    )


def _write_json(path, value):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        stage = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.close()
            stage.replace(path)
        finally:
            stage.unlink(missing_ok=True)


class _NonfiniteTrial(Exception):
    pass


def _validate_epoch(context):
    if not math.isfinite(context.metrics["energy"]):
        raise _NonfiniteTrial(
            f"Nonfinite training energy at epoch {context.epoch_idx + 1}."
        )


def _measure(train_data, validation_data, config, seed, epochs, validation_batch_size):
    model = build_graph(train_data[0].shape[1], train_data[1].shape[1], config)
    start = perf_counter()
    try:
        trained = train_fabricpc(
            train_data,
            config,
            model,
            seed,
            epochs=epochs,
            epoch_callback=_validate_epoch,
        )
        x, y = validation_data
        batches = (
            {"x": x[indices], "y": y[indices]}
            for indices in _batches(np.arange(len(x)), validation_batch_size)
        )
        scores = evaluate(
            trained.params,
            model,
            batches,
            {},
            jax.random.fold_in(jax.random.PRNGKey(seed), 9),
        )
        accuracy, loss = scores["accuracy"], scores["cross_entropy"]
        if not 0 <= accuracy <= 1 or not math.isfinite(loss):
            raise _NonfiniteTrial("Nonfinite validation metrics.")
    except _NonfiniteTrial as error:
        return {
            "status": "invalid",
            "accuracy": None,
            "cross_entropy": None,
            "seconds": perf_counter() - start,
            "reason": str(error),
        }
    return {
        "status": "ok",
        "accuracy": accuracy,
        "cross_entropy": loss,
        "seconds": perf_counter() - start,
        "reason": "",
    }


def _rank(prior, measurements):
    ranking = []
    for candidate in prior:
        trials = measurements[candidate]
        if any(row["status"] != "ok" for row in trials):
            continue
        accuracy = np.asarray([row["accuracy"] for row in trials])
        ranking.append(
            {
                "candidate": candidate,
                "mean_validation_accuracy": float(accuracy.mean()),
                "validation_accuracy_sd": (
                    float(accuracy.std(ddof=1)) if len(trials) > 1 else None
                ),
                "mean_validation_cross_entropy": float(
                    np.mean([row["cross_entropy"] for row in trials])
                ),
            }
        )
    return sorted(
        ranking,
        key=lambda row: (
            -row["mean_validation_accuracy"],
            row["mean_validation_cross_entropy"],
            row["candidate"],
        ),
    )


def tune_fabricpc(
    train_data, validation_data, config, output_dir, *, ranges=None, log_progress=True
):
    """Screen a grid and select the best finalist on paired validation seeds."""
    _validate_data(train_data)
    _validate_data(validation_data)
    study = _study(config, train_data, validation_data, ranges)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = output_dir / "trial_cache"
    cache.mkdir(exist_ok=True)
    execution = {
        "jax_version": jax.__version__,
        "backend": jax.default_backend(),
        "devices": [device.device_kind for device in jax.local_devices()],
    }
    cache_metadata = {"study": study, "execution": execution}
    study_path = cache / "study.json"
    if study_path.is_file():
        if json.loads(study_path.read_text()) != cache_metadata:
            raise ValueError(
                "Cached tuning trials belong to a different dataset, tuning plan, or JAX runtime."
            )
    else:
        _write_json(study_path, cache_metadata)

    ranges, stages = study["ranges"], study["stages"]
    candidates = [
        dict(zip(ranges, values, strict=True)) for values in product(*ranges.values())
    ]
    active = list(range(len(candidates)))
    all_trials = []
    stage_results = []
    for stage in stages:
        measurements = {}
        for candidate in active:
            settings = candidates[candidate]
            trial_config = replace(config, **settings)
            trials = []
            for seed in stage["seeds"]:
                trial_path = cache / f"{stage['name']}-{candidate}-{seed}.json"
                if trial_path.is_file():
                    outcome = json.loads(trial_path.read_text())
                else:
                    outcome = _measure(
                        train_data,
                        validation_data,
                        trial_config,
                        seed,
                        stage["epochs"],
                        study["validation_batch_size"],
                    )
                    _write_json(trial_path, outcome)
                trials.append(outcome)
                all_trials.append(
                    dict(
                        stage=stage["name"],
                        candidate=candidate,
                        seed=seed,
                        epochs=stage["epochs"],
                        **settings,
                        **outcome,
                    )
                )
                score = outcome["accuracy"]
                result = (
                    f"validation accuracy {score:.2%}"
                    if score is not None
                    else outcome["reason"]
                )
                message = f"{stage['name']} | candidate {candidate + 1}/{len(candidates)} | seed {seed} | {result}"
                if log_progress:
                    with (output_dir / "tuning_progress.log").open(
                        "a", encoding="utf-8"
                    ) as stream:
                        stream.write(message + "\n")
                print(message, flush=True)
            measurements[candidate] = trials
        ranking = _rank(active, measurements)
        if not ranking:
            raise RuntimeError(
                f"No finite FabricPC candidates completed the {stage['name']} stage."
            )
        stage_results.append(
            {
                **stage,
                "evaluated": len(active),
                "ranking": [
                    {**row, "settings": candidates[row["candidate"]]} for row in ranking
                ],
            }
        )
        active = [row["candidate"] for row in ranking[: stage["keep"]]]

    with (output_dir / "tuning_trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_trials[0]))
        writer.writeheader()
        writer.writerows(all_trials)
    summary = {
        "study": study,
        "execution": execution,
        "stages": stage_results,
        "best": stage_results[-1]["ranking"][0],
    }
    _write_json(output_dir / "tuning_summary.json", summary)
    return summary


def apply_tuning(config, summary, train_data, validation_data):
    """Apply the winner when it was measured on this exact split and budget."""
    if summary["study"] != _study(config, train_data, validation_data):
        raise ValueError(
            "Saved tuning results do not match this training and validation split or configuration."
        )
    return replace(config, **summary["best"]["settings"])
