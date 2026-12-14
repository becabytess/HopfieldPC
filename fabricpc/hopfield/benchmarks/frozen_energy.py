"""Paired, frozen-network energy experiments for the benchmark notebooks."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import subprocess
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from functools import partial
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import MappingProxyType
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from fabricpc.core.activations import (
    ReLUActivation,
    SigmoidActivation,
    SoftmaxActivation,
    TanhActivation,
)
from fabricpc.core.energy import CrossEntropyEnergy
from fabricpc.core.inference import InferenceSGD, gather_inputs, run_inference
from fabricpc.core.initializers import XavierInitializer, initialize
from fabricpc.core.scaling import scale_inputs
from fabricpc.core.topology import Edge
from fabricpc.core.types import GraphParams, NodeParams
from fabricpc.graph_assembly import TaskMap, graph
from fabricpc.graph_initialization import initialize_graph_state, initialize_params
from fabricpc.hopfield import (
    initialize_hopfield_ema,
    initialize_hopfield_hybrid,
    initialize_hopfield_kalman,
    initialize_hopfield_momentum,
    update_hopfield_ema,
    update_hopfield_hybrid,
    update_hopfield_kalman,
    update_hopfield_momentum,
)
from fabricpc.nodes import (
    HopfieldLinear,
    IdentityNode,
    JKUHopfieldLinear,
    Linear,
    StorkeyHopfield,
)
from fabricpc.training import evaluate, train

ARMS = ("fabricpc", "ema", "momentum", "kalman", "hybrid", "storkey")
EXPERIMENT_ARMS = ("fabricpc", "fixed", *ARMS[1:])
MEMORY_SETTINGS = frozenset(
    {
        "beta",
        "memory_strength",
        "ema_alpha",
        "gamma",
        "process_noise",
        "noise_floor",
        "initial_uncertainty",
        "storkey_learning_rate",
        "storkey_weight_decay",
    }
)
LAYERS = ("pixels", "hidden1", "hidden2", "class", "graph")
COMPONENTS = ("pc", "memory", "total")
HIDDEN_LAYERS = ("hidden1", "hidden2")
BATCH_LAYER_COLUMNS = {
    "hidden1": "hidden1_energy",
    "hidden2": "hidden2_energy",
    "class": "output_energy",
    "graph": "total_energy",
}
BATCH_KEYS = ("seed", "method", "epoch", "batch", "samples")
BATCH_LAYER_LOG = "batch_layer_energy.csv"
STORKEY_BUFFER = "storkey_matrix"
HIDDEN_ACTIVATIONS = {
    "sigmoid": SigmoidActivation,
    "tanh": TanhActivation,
    "relu": ReLUActivation,
}
LOG_FILES = {
    "batch": (
        "energy_by_batch.csv",
        "seed method epoch batch samples read_bank_version layer component mean_energy",
    ),
    "batch_layers": (
        BATCH_LAYER_LOG,
        " ".join((*BATCH_KEYS, *BATCH_LAYER_COLUMNS.values())),
    ),
    "epoch": (
        "energy_by_epoch.csv",
        "seed method phase epoch samples layer component mean_energy",
    ),
    "timing": (
        "timing_by_epoch.csv",
        "seed method epoch samples inference_s memory_update_s energy_logging_s probe_s",
    ),
    "warmup": (
        "warmup.csv",
        "seed method inference_s memory_update_s energy_logging_s",
    ),
    "storage": ("memory_storage.csv", "seed method layer field shape dtype bytes"),
    "wall_time": ("wall_time.csv", "seed method wall_s"),
    "test": ("test_predictions.csv", "seed method samples accuracy cross_entropy"),
}


@dataclass(frozen=True)
class BenchmarkConfig:
    seeds: tuple[int, ...] = (0, 1, 2, 3)
    pretrain_epochs: int = 20
    adaptation_epochs: int = 20
    batch_size: int = 200
    hidden_widths: tuple[int, int] = (256, 64)
    infer_steps: int = 20
    eta_infer: float = 0.05
    learning_rate: float = 0.001
    weight_decay: float = 0.1
    prototypes_per_class: int = 4
    memory_strength: float = 0.25
    beta: float = 2.0
    ema_alpha: float = 0.25
    gamma: float = 0.5
    process_noise: float = 0.25
    noise_floor: float = 1.0
    initial_uncertainty: float = 1.0
    storkey_learning_rate: float = 0.001
    storkey_weight_decay: float = 0.1
    stability_window: int = 5
    stability_drift_limit: float = 0.01
    stability_fluctuation_limit: float = 0.01
    smoke: bool = False
    hidden_activation: str = "sigmoid"
    memory_layers: tuple[str, ...] = HIDDEN_LAYERS

    def __post_init__(self):
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be distinct and nonempty.")
        if not self.smoke and len(self.seeds) < 4:
            raise ValueError("A full benchmark requires at least four seeds.")
        if len(self.hidden_widths) != 2 or min(self.hidden_widths) < 1:
            raise ValueError("hidden_widths must contain two positive widths.")
        if (
            min(
                self.pretrain_epochs,
                self.adaptation_epochs,
                self.batch_size,
                self.infer_steps,
                self.prototypes_per_class,
            )
            < 1
        ):
            raise ValueError(
                "Epochs, batch size, inference steps, and prototypes must be positive."
            )
        if self.stability_window < 3:
            raise ValueError("Use at least three epochs for the stabilization window.")
        if self.hidden_activation not in HIDDEN_ACTIVATIONS:
            raise ValueError(f"Unknown hidden activation {self.hidden_activation!r}.")
        if not self.memory_layers or len(set(self.memory_layers)) != len(
            self.memory_layers
        ):
            raise ValueError("Specify at least one distinct hidden layer for memory.")
        if any(layer not in HIDDEN_LAYERS for layer in self.memory_layers):
            raise ValueError("Associative memory belongs on hidden1 or hidden2.")


class StorkeyMemoryLinear(Linear):
    """Reuse the native Storkey computation on an ordinary linear projection."""

    def __init__(self, shape, name, *, hopfield_strength, **options):
        super().__init__(shape=shape, name=name, **options)
        self._extra_config = MappingProxyType(
            {
                **self._extra_config,
                "hopfield_strength": hopfield_strength,
                "enforce_symmetry": True,
                "zero_diagonal": False,
            }
        )

    @staticmethod
    def predict(params, inputs, state, node_info):
        # Linear's auxiliary value is the shared projection before activation.
        _, probe = Linear.predict(params, inputs, state, node_info)
        key = next(iter(inputs))
        memory = NodeParams(weights={key: state.buffers[STORKEY_BUFFER]}, biases={})
        return StorkeyHopfield.predict(memory, {key: probe}, state, node_info)

    @staticmethod
    def energy(params, inputs, state, aux, node_info):
        return StorkeyHopfield.energy(params, inputs, state, aux, node_info)


class StorkeyMemoryState(NamedTuple):
    matrix: jax.Array
    opt_state: optax.OptState
    version: jax.Array

    def node_buffers(self):
        return {STORKEY_BUFFER: self.matrix}


class JKUMemoryState(NamedTuple):
    patterns: jax.Array
    opt_state: optax.OptState
    version: jax.Array

    def node_buffers(self):
        return {}


def build_hidden_nodes(config, memory_node=Linear, *, weight_init=None):
    """Construct the configured hidden layers with the supplied memory node."""
    return {
        name: (memory_node if name in config.memory_layers else Linear)(
            shape=(width,),
            name=name,
            activation=HIDDEN_ACTIVATIONS[config.hidden_activation](),
            weight_init=weight_init,
        )
        for name, width in zip(HIDDEN_LAYERS, config.hidden_widths, strict=True)
    }


def build_graph(
    input_width,
    classes,
    config,
    *,
    arm="fabricpc",
    hidden1=None,
    hidden2=None,
    frozen=False,
):
    """Build the shared linear graph for pretraining or checkpoint inference."""
    projection_initializer = None if frozen else XavierInitializer()
    pixels = IdentityNode(shape=(input_width,), name="pixels")
    if hidden1 is None or hidden2 is None:
        if arm == "fabricpc":
            memory_node = Linear
        elif arm == "storkey":
            memory_node = partial(
                StorkeyMemoryLinear, hopfield_strength=config.memory_strength
            )
        elif arm == "jku":
            memory_node = partial(
                JKUHopfieldLinear,
                num_patterns=classes * config.prototypes_per_class,
                hopfield_strength=config.memory_strength,
                beta=config.beta,
            )
        else:
            memory_node = partial(
                HopfieldLinear,
                hopfield_strength=config.memory_strength,
                beta=config.beta,
            )
        hidden = build_hidden_nodes(
            config, memory_node, weight_init=projection_initializer
        )
        hidden1 = hidden["hidden1"] if hidden1 is None else hidden1
        hidden2 = hidden["hidden2"] if hidden2 is None else hidden2
    output = Linear(
        shape=(classes,),
        name="class",
        activation=SoftmaxActivation(),
        energy=CrossEntropyEnergy(),
        weight_init=projection_initializer,
    )
    return graph(
        nodes=[pixels, hidden1, hidden2, output],
        edges=[
            Edge(source=pixels, target=hidden1.slot("in")),
            Edge(source=hidden1, target=hidden2.slot("in")),
            Edge(source=hidden2, target=output.slot("in")),
        ],
        task_map=TaskMap(x=pixels, y=output),
        inference=InferenceSGD(
            eta_infer=config.eta_infer, infer_steps=config.infer_steps
        ),
    )


def inference_functions(structure):
    @jax.jit
    def settle(params, batch, key, buffers):
        clamps = {"pixels": batch["x"], "class": batch["y"]}
        initial = initialize_graph_state(
            structure,
            batch["x"].shape[0],
            key,
            clamps,
            params=params,
            node_buffers=buffers,
        )
        return run_inference(params, initial, clamps, structure)

    @jax.jit
    def energies(params, state):
        rows = []
        for name in LAYERS[:-1]:
            info = structure.nodes[name].node_info
            inputs = scale_inputs(
                gather_inputs(info, structure, state), info.scaling_config
            )
            node_params = params.nodes[name]
            # The solver caches energies before its final latent update.
            # Refresh the predictions and energy terms at the actual final latents.
            refreshed = info.node_class.forward(
                node_params, inputs, state.nodes[name], info
            )
            pc = jnp.mean(Linear.energy(node_params, inputs, refreshed, None, info))
            total = jnp.mean(refreshed.energy)
            rows.append(jnp.stack((pc, total - pc, total)))
        values = jnp.stack(rows)
        return jnp.concatenate((values, values.sum(axis=0, keepdims=True)))

    return settle, energies


def storkey_update(structure, optimizer, *, layer="hidden2"):
    info = structure.nodes[layer].node_info

    @jax.jit
    def update(memory, params, state):
        inputs = scale_inputs(
            gather_inputs(info, structure, state), info.scaling_config
        )
        settled = state.nodes[layer]

        def local_energy(matrix):
            snapshot = settled._replace(buffers={STORKEY_BUFFER: matrix})
            result = info.node_class.forward(
                params.nodes[layer], inputs, snapshot, info
            )
            return jnp.mean(result.energy)

        grad = jax.grad(local_energy)(memory.matrix)
        updates, opt_state = optimizer.update(grad, memory.opt_state, memory.matrix)
        matrix = optax.apply_updates(memory.matrix, updates)
        candidate = StorkeyMemoryState(matrix, opt_state, memory.version + 1)
        valid = memory.version < jnp.iinfo(jnp.int32).max
        for leaf in jax.tree_util.tree_leaves(candidate):
            valid = valid & jnp.all(jnp.isfinite(leaf))
        return jax.lax.cond(valid, lambda: candidate, lambda: memory)

    return update


def initialize_storkey_memory(config, structure, key, *, layer="hidden2"):
    """Initialize the symmetric matrix, optimizer state, and local write."""
    info = structure.nodes[layer].node_info
    width = info.shape[0]
    matrix = initialize(key, (width, width), XavierInitializer())
    matrix = StorkeyHopfield._prepare_W(matrix, info.node_config)
    optimizer = optax.adamw(
        config.storkey_learning_rate, weight_decay=config.storkey_weight_decay
    )
    return StorkeyMemoryState(
        matrix, optimizer.init(matrix), jnp.zeros((), jnp.int32)
    ), storkey_update(structure, optimizer, layer=layer)


def initialize_arm(arm, prototypes, config, structure, key, *, layer="hidden2"):
    if arm == "fabricpc":
        return None, None
    if arm == "storkey":
        return initialize_storkey_memory(config, structure, key, layer=layer)
    if arm == "jku":
        return initialize_jku_memory(prototypes, config, structure, layer=layer)
    if arm == "fixed":
        return initialize_hopfield_ema(prototypes), None
    noise = dict(process_noise=config.process_noise, noise_floor=config.noise_floor)
    prior = config.initial_uncertainty
    if arm == "ema":
        state = initialize_hopfield_ema(prototypes)
        update = partial(update_hopfield_ema, alpha=config.ema_alpha)
    elif arm == "momentum":
        state = initialize_hopfield_momentum(prototypes)
        update = partial(update_hopfield_momentum, gamma=config.gamma)
    elif arm == "kalman":
        state = initialize_hopfield_kalman(prototypes, initial_uncertainty=prior)
        update = partial(update_hopfield_kalman, **noise)
    else:
        state = initialize_hopfield_hybrid(prototypes, initial_uncertainty=prior)
        update = partial(update_hopfield_hybrid, gamma=config.gamma, **noise)

    @jax.jit
    def apply(bank, _params, settled):
        return update(bank, settled.nodes[layer].z_latent)

    return state, apply


def initialize_jku_memory(prototypes, config, structure, *, layer):
    """Train just this layer's lookup patterns with the shared AdamW settings."""
    info = structure.nodes[layer].node_info
    optimizer = optax.adamw(config.learning_rate, weight_decay=config.weight_decay)

    def loss(patterns, latents):
        return jnp.mean(JKUHopfieldLinear.memory_energy(latents, patterns, info))

    def update(memory, _params, settled):
        latents = jax.lax.stop_gradient(settled.nodes[layer].z_latent)
        grad = jax.grad(loss)(memory.patterns, latents)
        updates, opt_state = optimizer.update(grad, memory.opt_state, memory.patterns)
        patterns = optax.apply_updates(memory.patterns, updates)
        candidate = JKUMemoryState(patterns, opt_state, memory.version + 1)
        valid = memory.version < jnp.iinfo(jnp.int32).max
        for leaf in jax.tree_util.tree_leaves(candidate):
            valid = valid & jnp.all(jnp.isfinite(leaf))
        return jax.lax.cond(valid, lambda: candidate, lambda: memory)

    return JKUMemoryState(
        prototypes, optimizer.init(prototypes), jnp.zeros((), jnp.int32)
    ), update


def _bind_jku_patterns(params, memory):
    nodes = dict(params.nodes)
    for layer, state in memory.items():
        nodes[layer] = JKUHopfieldLinear.with_patterns(nodes[layer], state.patterns)
    return GraphParams(nodes=nodes)


def _initialize_layer_memories(arm, prototypes, config, structure, key, initializer):
    if arm == "fabricpc":
        return {}, None
    initialize_layer = initializer or partial(initialize_arm, arm)
    memory, update_by_layer = {}, {}
    for layer in config.memory_layers:
        # Preserve the original seeded draw for hidden2 in single-layer reports.
        layer_key = key if layer == "hidden2" else jax.random.fold_in(key, 1)
        memory[layer], update_by_layer[layer] = initialize_layer(
            prototypes[layer], config, structure, layer_key, layer=layer
        )
    if arm == "fixed":
        return memory, None

    @jax.jit
    def update(memories, params, settled):
        return {
            layer: write(memories[layer], params, settled)
            for layer, write in update_by_layer.items()
        }

    return memory, update


def _select_per_class(labels, count, seed):
    rng = np.random.default_rng(seed)
    selected = []
    for label in range(labels.shape[1]):
        candidates = np.flatnonzero(labels[:, label] == 1)
        if len(candidates) < count:
            raise ValueError(
                f"Class {label} needs at least {count} initializer examples."
            )
        selected.extend(rng.choice(candidates, size=count, replace=False))
    return np.asarray(selected)


def _device_batch(data, indices):
    x, y = data
    return jax.block_until_ready(jax.device_put({"x": x[indices], "y": y[indices]}))


def _batches(order, size):
    for start in range(0, len(order), size):
        yield order[start : start + size]


def _batch_sizes(count, size):
    return {min(count, size), count % size} - {0}


def _adaptation_batches(data, config, seed, epoch):
    order = np.random.default_rng([seed, 7, epoch]).permutation(len(data[0]))
    inference_key = jax.random.fold_in(jax.random.PRNGKey(seed), 5)
    epoch_key = jax.random.fold_in(inference_key, epoch)
    for index, rows in enumerate(_batches(order, config.batch_size)):
        yield index, len(rows), _device_batch(data, rows), jax.random.fold_in(
            epoch_key, index
        )


def evaluate_memory(params, structure, memory, data, seed):
    """Evaluate predictions with input clamps and read-only memory."""
    x, y = data
    batches = (
        {"x": x[indices], "y": y[indices]}
        for indices in _batches(np.arange(len(x)), 200)
    )
    return evaluate(
        params,
        structure,
        batches,
        {},
        jax.random.fold_in(jax.random.PRNGKey(seed), 9),
        node_buffers=_buffers(memory),
    )


def memory_config(config, settings):
    """Apply per-method settings while preserving the shared checkpoint protocol."""
    extra = settings.keys() - MEMORY_SETTINGS
    if extra:
        raise ValueError(f"Unsupported memory settings: {', '.join(sorted(extra))}.")
    return replace(config, **settings)


class PretrainingBatches:
    def __init__(self, data, batch_size, seed):
        self.data = data
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return math.ceil(len(self.data[0]) / self.batch_size)

    def __iter__(self):
        for indices in _batches(
            self.rng.permutation(len(self.data[0])), self.batch_size
        ):
            yield {"x": self.data[0][indices], "y": self.data[1][indices]}


def train_fabricpc(data, config, structure, seed, *, epochs, epoch_callback=None):
    """Fit the plain FabricPC checkpoint with the benchmark's paired seed stream."""
    key = jax.random.PRNGKey(seed)
    loader = PretrainingBatches(
        data, config.batch_size, np.random.SeedSequence([seed, 1])
    )
    return train(
        initialize_params(structure, key),
        structure,
        loader,
        optax.adamw(config.learning_rate, weight_decay=config.weight_decay),
        {"num_epochs": epochs},
        jax.random.fold_in(key, 2),
        verbose=False,
        epoch_callback=epoch_callback,
    )


def _fingerprint(arrays):
    digest = hashlib.sha256()
    for value in arrays:
        array = np.ascontiguousarray(value)
        digest.update(repr((array.shape, array.dtype.str)).encode())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _checkpoint_arrays(params):
    leaves, tree = jax.tree_util.tree_flatten_with_path(params)
    return {jax.tree_util.keystr(key): np.asarray(value) for key, value in leaves}, tree


def _read_checkpoint(path, names, tree, fingerprint):
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != set(names):
            raise ValueError(
                f"Checkpoint parameter names do not match the graph in {path}."
            )
        restored = [jnp.asarray(saved[name]) for name in names]
    if _fingerprint(restored) != fingerprint:
        raise RuntimeError(f"Frozen checkpoint fingerprint mismatch in {path}.")
    return tree.unflatten(restored)


def _checkpoint(params, path):
    arrays, tree = _checkpoint_arrays(params)
    fingerprint = _fingerprint(arrays.values())
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        np.savez(staged, **arrays)
        restored = _read_checkpoint(staged, arrays, tree, fingerprint)
        staged.replace(path)
    return restored, fingerprint


def _checkpoint_layout(structure):
    # Linear node parameter keys are determined by graph edges and use_bias.
    nodes = {
        name: NodeParams(
            weights={edge: 0 for edge in layer.node_info.in_edges},
            biases=(
                {"b": 0}
                if layer.node_info.in_degree
                and layer.node_info.node_config.get("use_bias", True)
                else {}
            ),
        )
        for name, layer in structure.nodes.items()
    }
    arrays, tree = _checkpoint_arrays(GraphParams(nodes=nodes))
    return tuple(arrays), tree


def _timed(fn, *args):
    started = perf_counter()
    result = jax.block_until_ready(fn(*args))
    return result, perf_counter() - started


def _write_energy(writer, prefix, values, *, versions=None):
    for layer, row in zip(LAYERS, values, strict=True):
        layer_prefix = (
            (*prefix, versions.get(layer, 0)) if versions is not None else prefix
        )
        writer.writerows(
            (*layer_prefix, layer, component, float(energy))
            for component, energy in zip(COMPONENTS, row, strict=True)
        )


def export_batch_layer_energy(source, destination):
    """Recover the one-row-per-batch log from a previously saved long-form CSV."""
    destination = Path(destination)
    with TemporaryDirectory(dir=destination.parent) as directory:
        staged = Path(directory) / destination.name
        with (
            Path(source).open(newline="") as stream,
            staged.open("w", newline="") as target,
        ):
            reader = csv.DictReader(stream)
            writer = csv.writer(target)
            writer.writerow((*BATCH_KEYS, *BATCH_LAYER_COLUMNS.values()))
            for batch, rows in groupby(
                reader, key=lambda row: tuple(row[key] for key in BATCH_KEYS)
            ):
                totals = {
                    row["layer"]: row["mean_energy"]
                    for row in rows
                    if row["component"] == "total"
                }
                writer.writerow(
                    (*batch, *(totals[layer] for layer in BATCH_LAYER_COLUMNS))
                )
        staged.replace(destination)


def _buffers(memory):
    return {layer: state.node_buffers() for layer, state in memory.items()} or None


def _read_versions(memory):
    versions = {layer: int(state.version) for layer, state in memory.items()}
    versions["graph"] = None if len(versions) > 1 else next(iter(versions.values()), 0)
    return versions


def _storage_rows(memory):
    if not memory:
        return [("none", "none", "", "", 0)]
    return [
        (
            layer,
            jax.tree_util.keystr(path),
            str(leaf.shape),
            str(leaf.dtype),
            leaf.nbytes,
        )
        for layer, state in memory.items()
        for path, leaf in jax.tree_util.tree_flatten_with_path(state)[0]
    ]


def _probe(params, memory, probe, batch_size, settle, energies, key):
    total = np.zeros((len(LAYERS), len(COMPONENTS)), dtype=np.float64)
    for index, indices in enumerate(_batches(np.arange(len(probe[0])), batch_size)):
        final = settle(
            params,
            _device_batch(probe, indices),
            jax.random.fold_in(key, index),
            _buffers(memory),
        )
        total += np.asarray(energies(params, final), dtype=np.float64) * len(indices)
    return total / len(probe[0])


def stabilization(values, config):
    """Assess drift and residual fluctuation on the final fixed-probe window."""
    if len(values) < config.stability_window:
        return {"status": "insufficient_epochs", "window_epochs": len(values)}
    recent = np.asarray(values[-config.stability_window :], dtype=np.float64)
    epoch = np.arange(len(recent), dtype=np.float64)
    slope, intercept = np.polyfit(epoch, recent, 1)
    scale = max(float(np.mean(np.abs(recent))), 1e-8)
    drift = abs(slope) * (len(recent) - 1) / scale
    fluctuation = (
        float(np.sqrt(np.mean((recent - (slope * epoch + intercept)) ** 2))) / scale
    )
    drifting = drift > config.stability_drift_limit
    fluctuating = fluctuation > config.stability_fluctuation_limit
    if drifting and fluctuating:
        status = "drift_and_fluctuation"
    elif drifting:
        status = "drifting"
    elif fluctuating:
        status = "fluctuating"
    else:
        status = "stabilized"
    return {
        "status": status,
        "window_epochs": len(recent),
        "slope_per_epoch": float(slope),
        "relative_window_drift": float(drift),
        "relative_fluctuation": fluctuation,
    }


def _validate_data(data):
    x, y = data
    if (
        x.ndim != 2
        or y.ndim != 2
        or len(x) != len(y)
        or not len(x)
        or x.dtype != np.float32
        or y.dtype != np.float32
    ):
        raise ValueError(
            "Use nonempty float32 flattened images and float32 one-hot targets."
        )
    if (
        not np.isfinite(x).all()
        or not np.all((y == 0) | (y == 1))
        or not np.all(y.sum(axis=1) == 1)
    ):
        raise ValueError("Images must be finite and targets must be one-hot.")


def _run_arm(
    arm,
    seed,
    params,
    fingerprint,
    prototypes,
    train_data,
    probe,
    config,
    logs,
    progress,
    *,
    structure=None,
    initialize_memory=None,
):
    if structure is None:
        structure = build_graph(
            train_data[0].shape[1], train_data[1].shape[1], config, arm=arm, frozen=True
        )
    settle, energies = inference_functions(structure)
    key = jax.random.PRNGKey(seed)
    memory_key = jax.random.fold_in(key, 4)
    memory, update = _initialize_layer_memories(
        arm, prototypes, config, structure, memory_key, initialize_memory
    )
    read_params = _bind_jku_patterns(params, memory) if arm == "jku" else params
    logs["storage"].writerows((seed, arm, *row) for row in _storage_rows(memory))
    inference_key = jax.random.fold_in(key, 5)
    probe_key = jax.random.fold_in(key, 6)
    training_sizes = _batch_sizes(len(train_data[0]), config.batch_size)
    probe_sizes = _batch_sizes(len(probe[0]), config.batch_size)
    infer_warm = update_warm = log_warm = 0.0
    for size in sorted(training_sizes | probe_sizes):
        data = train_data if size in training_sizes else probe
        warm_batch = _device_batch(data, np.arange(size))
        warm_state, elapsed = _timed(
            settle, read_params, warm_batch, inference_key, _buffers(memory)
        )
        infer_warm += elapsed
        _, elapsed = _timed(energies, read_params, warm_state)
        log_warm += elapsed
        if update is not None and size in training_sizes:
            _, elapsed = _timed(update, memory, params, warm_state)
            update_warm += elapsed
    logs["warmup"].writerow((seed, arm, infer_warm, update_warm, log_warm))
    history = []
    initial_probe = _probe(
        read_params, memory, probe, config.batch_size, settle, energies, probe_key
    )
    if not np.isfinite(initial_probe).all():
        raise FloatingPointError(
            f"Nonfinite initial probe energy in {arm}, seed {seed}."
        )
    _write_energy(logs["epoch"], (seed, arm, "probe", 0, len(probe[0])), initial_probe)
    for epoch in range(1, config.adaptation_epochs + 1):
        samples_per_epoch = len(train_data[0])
        totals = np.zeros((len(LAYERS), len(COMPONENTS)), dtype=np.float64)
        infer_seconds = update_seconds = logging_seconds = 0.0
        for batch_index, samples, batch, batch_key in _adaptation_batches(
            train_data, config, seed, epoch
        ):
            state, elapsed = _timed(
                settle, read_params, batch, batch_key, _buffers(memory)
            )
            infer_seconds += elapsed
            logging_start = perf_counter()
            values = np.asarray(energies(read_params, state), dtype=np.float64)
            if not np.isfinite(values).all():
                raise FloatingPointError(
                    f"Nonfinite energy in {arm}, seed {seed}, epoch {epoch}, batch {batch_index}."
                )
            prefix = (seed, arm, epoch, batch_index, samples)
            _write_energy(
                logs["batch"],
                prefix,
                values,
                versions=_read_versions(memory),
            )
            logs["batch_layers"].writerow(
                (
                    *prefix,
                    *(
                        float(values[LAYERS.index(layer), -1])
                        for layer in BATCH_LAYER_COLUMNS
                    ),
                )
            )
            totals += values * samples
            logging_seconds += perf_counter() - logging_start
            if update is not None:
                memory, elapsed = _timed(update, memory, params, state)
                update_seconds += elapsed
                if arm == "jku":
                    read_params = _bind_jku_patterns(params, memory)
        _write_energy(
            logs["epoch"],
            (seed, arm, "training", epoch, samples_per_epoch),
            totals / samples_per_epoch,
        )
        probe_start = perf_counter()
        measured = _probe(
            read_params, memory, probe, config.batch_size, settle, energies, probe_key
        )
        probe_seconds = perf_counter() - probe_start
        if not np.isfinite(measured).all():
            raise FloatingPointError(
                f"Nonfinite probe energy in {arm}, seed {seed}, epoch {epoch}."
            )
        history.append(measured)
        _write_energy(
            logs["epoch"], (seed, arm, "probe", epoch, len(probe[0])), measured
        )
        logs["timing"].writerow(
            (
                seed,
                arm,
                epoch,
                samples_per_epoch,
                infer_seconds,
                update_seconds,
                logging_seconds,
                probe_seconds,
            )
        )
        progress(
            f"Seed {seed} | {arm} | epoch {epoch}/{config.adaptation_epochs} "
            f"| train PC {totals[-1, 0] / samples_per_epoch:.6g} | probe PC {measured[-1, 0]:.6g}"
        )
    if _fingerprint(jax.tree_util.tree_leaves(params)) != fingerprint:
        raise RuntimeError(f"Frozen weights or biases changed in {arm} at seed {seed}.")
    history = np.asarray(history)
    records = [
        dict(
            seed=seed,
            method=arm,
            layer=layer,
            component=component,
            final_energy=float(history[-1, i, j]),
            first_epoch=config.adaptation_epochs
            - min(config.stability_window, len(history))
            + 1,
            last_epoch=config.adaptation_epochs,
            **stabilization(history[:, i, j], config),
        )
        for i, layer in enumerate(LAYERS)
        for j, component in enumerate(COMPONENTS)
    ]
    return records, structure, memory


class FrozenSeed(NamedTuple):
    params: GraphParams
    fingerprint: str
    prototypes: dict[str, jax.Array]


@dataclass(frozen=True)
class PreparedBenchmark:
    train_data: tuple[np.ndarray, np.ndarray]
    probe_data: tuple[np.ndarray, np.ndarray]
    config: BenchmarkConfig
    output_dir: Path
    frozen: dict[int, FrozenSeed]

    def progress(self, message):
        with (self.output_dir / "progress.log").open("a", encoding="utf-8") as log:
            log.write(message + "\n")
        print(message, flush=True)


def _save_manifest(path, manifest):
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        staged.write_text(json.dumps(manifest, indent=2))
        staged.replace(path)


def prepare_benchmark(
    train_data, probe_data, config, output_dir, *, dataset, reuse=False
):
    """Pretrain each seed once and freeze checkpoints for independently run methods."""
    _validate_data(train_data)
    _validate_data(probe_data)
    if any(
        train.shape[1] != probe.shape[1]
        for train, probe in zip(train_data, probe_data, strict=True)
    ):
        raise ValueError("Training and probe widths must match.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=reuse)
    (output_dir / "methods").mkdir(exist_ok=reuse)
    prepared = PreparedBenchmark(train_data, probe_data, config, output_dir, frozen={})
    model = build_graph(train_data[0].shape[1], train_data[1].shape[1], config)
    baseline_settle, _ = inference_functions(model)
    manifest = dict(
        dataset=dataset,
        config=asdict(config),
        jax_version=jax.__version__,
        backend=jax.default_backend(),
        devices=[d.device_kind for d in jax.local_devices()],
        train_count=len(train_data[0]),
        probe_count=len(probe_data[0]),
        train_sha256=_fingerprint(train_data),
        probe_sha256=_fingerprint(probe_data),
        revision=subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        ).stdout.strip(),
        checkpoints={},
    )
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text())
        identity = (
            "dataset",
            "config",
            "train_sha256",
            "probe_sha256",
            "backend",
            "devices",
            "jax_version",
        )
        normalized = json.loads(json.dumps(manifest))
        mismatches = [
            field for field in identity if normalized[field] != saved.get(field)
        ]
        if mismatches:
            raise ValueError(
                f"Saved benchmark differs in {', '.join(mismatches)}. Choose a fresh output directory."
            )
        manifest = saved
    else:
        _save_manifest(manifest_path, manifest)
    checkpoint_names, checkpoint_tree = _checkpoint_layout(model)
    for seed in config.seeds:
        key = jax.random.PRNGKey(seed)
        checkpoint_path = output_dir / f"frozen_seed_{seed}.npz"
        fingerprint = manifest["checkpoints"].get(str(seed))
        if fingerprint is not None:
            checkpoint = _read_checkpoint(
                checkpoint_path, checkpoint_names, checkpoint_tree, fingerprint
            )
            prepared.progress(f"Loaded frozen FabricPC checkpoint for seed {seed}")
        else:
            prepared.progress(f"Pretraining shared FabricPC checkpoint for seed {seed}")

            def report_pretraining(ctx):
                prepared.progress(
                    f"Seed {seed} | shared pretraining | "
                    f"epoch {ctx.epoch_idx + 1}/{config.pretrain_epochs}"
                )

            trained = train_fabricpc(
                train_data,
                config,
                model,
                seed,
                epochs=config.pretrain_epochs,
                epoch_callback=report_pretraining,
            )
            checkpoint, fingerprint = _checkpoint(trained.params, checkpoint_path)
            manifest["checkpoints"][str(seed)] = fingerprint
            _save_manifest(manifest_path, manifest)
        indices = _select_per_class(
            train_data[1],
            config.prototypes_per_class,
            np.random.SeedSequence([seed, 3]),
        )
        initial = baseline_settle(
            checkpoint,
            _device_batch(train_data, indices),
            jax.random.fold_in(key, 8),
            None,
        )
        prepared.frozen[seed] = FrozenSeed(
            checkpoint,
            fingerprint,
            jax.block_until_ready(
                {layer: initial.nodes[layer].z_latent for layer in config.memory_layers}
            ),
        )
    return prepared


def run_method(
    prepared,
    arm,
    *,
    structure=None,
    initialize_memory=None,
    settings=None,
    test_data=None,
):
    """Run one method with its default or notebook-defined graph and per-layer memory."""
    if arm not in (*EXPERIMENT_ARMS, "jku"):
        raise ValueError(f"Unknown benchmark method {arm!r}.")
    if (structure is None) != (initialize_memory is None):
        raise ValueError(
            "Supply both a graph and a memory initializer for a custom method."
        )
    method_dir = prepared.output_dir / "methods" / arm
    summary_path = method_dir / "stability.json"
    if test_data is not None:
        _validate_data(test_data)
    settings = dict(settings or {})
    config = memory_config(prepared.config, settings)
    identity = {
        "settings": settings,
        "test_sha256": _fingerprint(test_data) if test_data is not None else None,
    }
    if summary_path.is_file():
        identity_path = method_dir / "settings.json"
        saved = (
            json.loads(identity_path.read_text())
            if identity_path.is_file()
            else {"settings": {}, "test_sha256": None}
        )
        if identity != saved:
            raise ValueError(
                f"Completed {arm} run uses different settings or test data."
            )
        if not (method_dir / BATCH_LAYER_LOG).is_file():
            export_batch_layer_energy(
                method_dir / "energy_by_batch.csv", method_dir / BATCH_LAYER_LOG
            )
        prepared.progress(f"Reusing completed {arm} run")
        return json.loads(summary_path.read_text())

    summaries = []
    with TemporaryDirectory(dir=method_dir.parent, prefix=f".{arm}-") as directory:
        stage = Path(directory)
        with ExitStack() as stack:
            logs = {}
            for name, (filename, header) in LOG_FILES.items():
                stream = stack.enter_context((stage / filename).open("w", newline=""))
                logs[name] = csv.writer(stream)
                logs[name].writerow(header.split())
            for seed, frozen in prepared.frozen.items():
                prepared.progress(f"Seed {seed} | starting {arm}")
                started = perf_counter()
                records, graph_structure, memory = _run_arm(
                    arm,
                    seed,
                    *frozen,
                    prepared.train_data,
                    prepared.probe_data,
                    config,
                    logs,
                    prepared.progress,
                    structure=structure,
                    initialize_memory=initialize_memory,
                )
                summaries.extend(records)
                logs["wall_time"].writerow((seed, arm, perf_counter() - started))
                if test_data is not None:
                    params = frozen.params
                    if arm == "jku":
                        params = _bind_jku_patterns(params, memory)
                    scores = evaluate_memory(
                        params, graph_structure, memory, test_data, seed
                    )
                    if not all(
                        math.isfinite(scores[key])
                        for key in ("accuracy", "cross_entropy")
                    ):
                        raise FloatingPointError(
                            f"Nonfinite test predictions for {arm}, seed {seed}."
                        )
                    logs["test"].writerow(
                        (
                            seed,
                            arm,
                            len(test_data[0]),
                            scores["accuracy"],
                            scores["cross_entropy"],
                        )
                    )
        (stage / summary_path.name).write_text(json.dumps(summaries, allow_nan=False))
        (stage / "settings.json").write_text(json.dumps(identity, indent=2))
        stage.rename(method_dir)
    prepared.progress(f"Completed {arm} across {len(prepared.frozen)} seeds")
    return summaries


def merge_method_logs(output_dir, arms=ARMS):
    """Consolidate completed method CSVs for cross-method analysis."""
    output_dir = Path(output_dir)
    methods = output_dir / "methods"
    missing = [arm for arm in arms if not (methods / arm / "stability.json").is_file()]
    if missing:
        raise ValueError(
            f"Run the remaining methods before comparing: {', '.join(missing)}"
        )
    for filename, _ in LOG_FILES.values():
        if filename == "test_predictions.csv" and not all(
            (methods / arm / filename).is_file() for arm in arms
        ):
            continue
        with (output_dir / filename).open("w", newline="") as target:
            for index, arm in enumerate(arms):
                with (methods / arm / filename).open(newline="") as source:
                    if index:
                        next(source)
                    shutil.copyfileobj(source, target)


def run_benchmark(train_data, probe_data, config, output_dir, *, dataset):
    """Pretrain and freeze once, run all six methods, and consolidate their logs."""
    prepared = prepare_benchmark(
        train_data, probe_data, config, output_dir, dataset=dataset
    )
    records = [row for arm in ARMS for row in run_method(prepared, arm)]
    merge_method_logs(prepared.output_dir)
    return records
