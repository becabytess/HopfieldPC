"""Build a trainable JKU classifier on a frozen FabricPC encoder."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import jax
import numpy as np

from fabricpc.core.types import GraphParams
from fabricpc.hopfield.benchmarks import frozen_energy as benchmark
from fabricpc.nodes import JKUHopfieldLinear

if __package__:
    from .compare_models import initial_prototypes, load_encoder_config
    from .data_loader import load_dataset
    from .run_config import inference_steps
else:
    from compare_models import initial_prototypes, load_encoder_config
    from data_loader import load_dataset
    from run_config import inference_steps


@dataclass(frozen=True)
class PreparedJKU:
    directory: Path
    manifest: dict
    config: benchmark.BenchmarkConfig
    datasets: dict
    params: GraphParams
    prototypes: dict

    @property
    def seed(self):
        return self.manifest["seed"]

    def encoder_identity(self):
        return {
            "dataset": self.manifest["dataset"],
            "split_sha256": self.manifest["split_sha256"],
            "checkpoint_sha256": self.manifest["checkpoint_sha256"],
            "seed": self.seed,
            "inference_steps": self.config.infer_steps,
            "batch_size": self.config.batch_size,
            "eta_infer": self.config.eta_infer,
            "hidden_activation": self.config.hidden_activation,
        }


def prepare_jku(directory, *, offline):
    manifest_path = directory / "encoder_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Run baseline_mnist_training.py first. Missing {manifest_path}."
        )
    manifest = json.loads(manifest_path.read_text())
    config = load_encoder_config(directory, manifest)
    config = replace(
        config,
        infer_steps=inference_steps(config.smoke),
        memory_layers=("hidden2",),
        prototypes_per_class=4,
    )
    datasets, split = load_dataset(
        manifest["dataset"], smoke=config.smoke, download=not offline
    )
    if split != manifest["split_sha256"]:
        raise ValueError(
            "The encoder checkpoint and loaded dataset use different splits."
        )
    train = datasets["train"]
    backbone = benchmark.build_graph(train[0].shape[1], train[1].shape[1], config)
    names, tree = benchmark._checkpoint_layout(backbone)
    params = benchmark._read_checkpoint(
        directory / "fabricpc.npz", names, tree, manifest["checkpoint_sha256"]
    )
    prototypes = initial_prototypes(params, backbone, train, config, manifest["seed"])
    return PreparedJKU(directory, manifest, config, datasets, params, prototypes)


def initialize_jku(prepared, settings):
    config = replace(
        prepared.config,
        beta=settings["beta"],
        memory_strength=settings["memory_strength"],
        learning_rate=settings["lookup_learning_rate"],
        weight_decay=settings["lookup_weight_decay"],
    )
    layers = benchmark.build_hidden_nodes(
        config,
        partial(
            JKUHopfieldLinear,
            num_patterns=len(prepared.prototypes["hidden2"]),
            retrieval_steps=settings["retrieval_steps"],
            beta=config.beta,
            hopfield_strength=config.memory_strength,
        ),
    )
    x, y = prepared.datasets["train"]
    structure = benchmark.build_graph(
        x.shape[1], y.shape[1], config, arm="jku", frozen=True, **layers
    )
    key = jax.random.fold_in(jax.random.PRNGKey(prepared.seed), 4)
    memory, update = benchmark._initialize_layer_memories(
        "jku", prepared.prototypes, config, structure, key, None
    )
    return structure, memory, update


def jku_training_batches(prepared):
    loader = benchmark.PretrainingBatches(
        prepared.datasets["train"],
        prepared.config.batch_size,
        np.random.SeedSequence([prepared.seed, 7]),
    )
    return loader, jax.random.fold_in(jax.random.PRNGKey(prepared.seed), 5)


def check_memory_updates(memory, expected):
    if any(int(state.version) != expected for state in memory.values()):
        raise FloatingPointError("JKU failed to commit every lookup-table update.")
