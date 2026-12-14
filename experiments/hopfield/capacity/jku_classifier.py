"""Train JKU classifiers from the baseline's exact pre-update parameters."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from fabricpc.core.energy import graph_energy
from fabricpc.core.inference import run_inference
from fabricpc.core.types import GraphParams, GraphStructure
from fabricpc.graph_initialization.state_initializer import initialize_graph_state
from fabricpc.hopfield.benchmarks import frozen_energy as benchmark
from fabricpc.nodes import JKUHopfieldLinear
from fabricpc.training.metrics import accuracy
from fabricpc.training.trainer import (
    build_clamps,
    grad_denominator,
    pc_weight_gradients,
)
from fabricpc.utils.dashboarding.inference_tracking import run_inference_with_history

if __package__:
    from .baseline_mnist_training import (
        LAYERS,
        encoder_training_batches,
        make_encoder_step,
    )
    from .compare_models import load_encoder_config
    from .data_loader import load_dataset
    from .run_config import (
        JKU_PROTOTYPE_CANDIDATE_LIMIT,
        JKU_PROTOTYPE_COUNT,
        JKU_PROTOTYPE_SEEDING,
        JKU_TUNING_VARIANT,
        JKU_VARIANTS,
        JKU_WARMUP_EPOCHS,
    )
else:
    from baseline_mnist_training import (
        LAYERS,
        encoder_training_batches,
        make_encoder_step,
    )
    from compare_models import load_encoder_config
    from data_loader import load_dataset
    from run_config import (
        JKU_PROTOTYPE_CANDIDATE_LIMIT,
        JKU_PROTOTYPE_COUNT,
        JKU_PROTOTYPE_SEEDING,
        JKU_TUNING_VARIANT,
        JKU_VARIANTS,
        JKU_WARMUP_EPOCHS,
    )


@dataclass(frozen=True)
class PreparedJKU:
    directory: Path
    manifest: dict
    config: benchmark.BenchmarkConfig
    datasets: dict
    initial_params: GraphParams
    backbone: GraphStructure
    variant: str

    @property
    def seed(self):
        return self.manifest["seed"]

    @property
    def output(self):
        return self.directory / "models" / "jku" / self.variant

    def tuning_identity(self):
        return {
            "dataset": self.manifest["dataset"],
            "split_sha256": self.manifest["split_sha256"],
            "initial_checkpoint_sha256": self.manifest["initial_checkpoint_sha256"],
            "variant": JKU_TUNING_VARIANT,
            "memory_layers": list(JKU_VARIANTS[JKU_TUNING_VARIANT]),
            "warmup_epochs": JKU_WARMUP_EPOCHS,
            "prototype_seeding": JKU_PROTOTYPE_SEEDING,
            "prototype_count": JKU_PROTOTYPE_COUNT,
            "prototype_candidate_limit": JKU_PROTOTYPE_CANDIDATE_LIMIT,
            "seed": self.seed,
            "inference_steps": self.config.infer_steps,
            "batch_size": self.config.batch_size,
            "eta_infer": self.config.eta_infer,
            "hidden_activation": self.config.hidden_activation,
            "learning_rate": self.config.learning_rate,
            "weight_decay": self.config.weight_decay,
        }


def prepare_jku(directory, *, variant, offline):
    manifest_path = directory / "encoder_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Run baseline_mnist_training.py first. Missing {manifest_path}."
        )
    manifest = json.loads(manifest_path.read_text())
    initial_path = directory / "fabricpc_initial.npz"
    initial_hash = manifest.get("initial_checkpoint_sha256")
    if not initial_hash or not initial_path.is_file():
        raise FileNotFoundError(
            "The baseline has no saved pre-update weights. Run "
            "baseline_mnist_training.py with this version to capture fabricpc_initial.npz."
        )
    config = replace(
        load_encoder_config(directory, manifest),
        memory_layers=JKU_VARIANTS[variant],
    )
    datasets, split = load_dataset(
        manifest["dataset"], smoke=config.smoke, download=not offline
    )
    if split != manifest["split_sha256"]:
        raise ValueError("The baseline and loaded dataset use different splits.")
    x, y = datasets["train"]
    backbone = benchmark.build_graph(x.shape[1], y.shape[1], config)
    names, tree = benchmark._checkpoint_layout(backbone)
    initial_params = benchmark._read_checkpoint(initial_path, names, tree, initial_hash)
    return PreparedJKU(
        directory, manifest, config, datasets, initial_params, backbone, variant
    )


def encoder_optimizer(prepared):
    return optax.adamw(
        prepared.config.learning_rate, weight_decay=prepared.config.weight_decay
    )


def select_prototypes(candidates, count, rng):
    """Use k-means++ seeding to choose real latents from a label-free pool."""
    points = np.asarray(candidates, dtype=np.float64)
    if not np.isfinite(points).all():
        raise FloatingPointError("The warm-up produced nonfinite JKU latents.")
    selected = np.empty(count, dtype=np.intp)
    available = np.ones(len(points), dtype=bool)
    nearest_squared = np.full(len(points), np.inf)
    weights = np.ones(len(points))
    for index in range(count):
        total = weights.sum()
        if total > 0:
            choice = rng.choice(len(points), p=weights / total)
        else:
            # Identical latents can exhaust the distance weights.
            choice = rng.choice(np.flatnonzero(available))
        selected[index] = choice
        available[choice] = False
        differences = points - points[choice]
        squared = np.einsum("ij,ij->i", differences, differences)
        np.minimum(nearest_squared, squared, out=nearest_squared)
        weights = nearest_squared
    return candidates[selected]


def warmup_prototypes(prepared, params):
    inputs = prepared.datasets["train"][0]
    candidate_count = min(len(inputs), JKU_PROTOTYPE_CANDIDATE_LIMIT)
    if candidate_count < JKU_PROTOTYPE_COUNT:
        raise ValueError(f"JKU needs at least {JKU_PROTOTYPE_COUNT} training inputs.")
    rng = np.random.default_rng([prepared.seed, 3])
    candidates = rng.choice(len(inputs), size=candidate_count, replace=False)

    @jax.jit
    def encode(params, inputs, key):
        clamps = {"pixels": inputs}
        initial = initialize_graph_state(
            prepared.backbone, inputs.shape[0], key, clamps, params=params
        )
        settled = run_inference(params, initial, clamps, prepared.backbone)
        return {
            layer: settled.nodes[layer].z_latent
            for layer in prepared.config.memory_layers
        }

    key = jax.random.fold_in(jax.random.PRNGKey(prepared.seed), 8)
    latents = {layer: [] for layer in prepared.config.memory_layers}
    batches = benchmark._batches(candidates, prepared.config.batch_size)
    for index, rows in enumerate(batches):
        encoded = encode(params, inputs[rows], jax.random.fold_in(key, index))
        for layer, values in encoded.items():
            latents[layer].append(np.asarray(values))
    return {
        layer: jnp.asarray(
            select_prototypes(
                np.concatenate(layer_batches),
                JKU_PROTOTYPE_COUNT,
                np.random.default_rng([prepared.seed, 4, LAYERS.index(layer)]),
            )
        )
        for layer, layer_batches in latents.items()
    }


def initialize_jku(prepared, settings, prototypes):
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
            num_patterns=next(iter(prototypes.values())).shape[0],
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
        "jku", prototypes, config, structure, key, None
    )
    return structure, memory, update


def make_joint_step(backbone, structure, optimizer, memory_update, *, with_progress):
    """Settle once, then update projections and lookup tables from local losses."""

    @jax.jit
    def step(state, batch, batch_key):
        params, opt_state, memory = state
        read_params = benchmark._bind_jku_patterns(params, memory)
        clamps = build_clamps(batch, structure, clamp_target=True)
        initial = initialize_graph_state(
            structure, batch["x"].shape[0], batch_key, clamps, params=read_params
        )
        if with_progress:
            settled, history = run_inference_with_history(
                read_params, initial, clamps, structure
            )
        else:
            settled = run_inference(read_params, initial, clamps, structure)

        # At fixed latents the recall term depends on the lookup table.
        # The ordinary PC prediction energies supply the local projection gradients.
        grads = pc_weight_gradients(params, settled, backbone, clamps)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        next_params = optax.apply_updates(params, updates)
        # Each table observes only its own layer's settled latent.
        next_memory = memory_update(memory, params, settled)
        next_state = (next_params, opt_state, next_memory)
        if not with_progress:
            return next_state
        energy = graph_energy(settled, structure) / grad_denominator(structure, clamps)
        correct, weights = accuracy.fn(settled, batch, structure)
        return (
            next_state,
            energy,
            tuple(history[layer]["energy"] for layer in LAYERS),
            correct.sum() / weights.sum(),
        )

    return step


def check_memory_updates(memory, expected):
    if any(int(state.version) != expected for state in memory.values()):
        raise FloatingPointError("JKU failed to commit every lookup-table update.")


def fit_epoch(state, step, loader, key):
    training_s = 0.0
    for batch in loader:
        key, batch_key = jax.random.split(key)
        batch = jax.block_until_ready(jax.device_put(batch))
        state, seconds = benchmark._timed(step, state, batch, batch_key)
        training_s += seconds
    return state, key, training_s


def tune_warmup(prepared):
    optimizer = encoder_optimizer(prepared)
    progress_step = make_encoder_step(prepared.backbone, optimizer)

    @jax.jit
    def step(state, batch, batch_key):
        return progress_step(state, batch, batch_key)[0]

    state = (prepared.initial_params, optimizer.init(prepared.initial_params))
    loader, key = encoder_training_batches(
        prepared.datasets["train"], prepared.config, prepared.seed
    )
    for epoch in range(1, JKU_WARMUP_EPOCHS + 1):
        state, key, _ = fit_epoch(state, step, loader, key)
        print(f"JKU warm-up epoch {epoch}/{JKU_WARMUP_EPOCHS}", flush=True)
    return (
        state,
        key,
        loader.rng.bit_generator.state,
        warmup_prototypes(prepared, state[0]),
    )
