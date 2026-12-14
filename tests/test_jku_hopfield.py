"""Check the JKU recurrence and the two gradient paths through the PC node."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from fabricpc.core.inference import run_inference
from fabricpc.graph_initialization import initialize_params
from fabricpc.graph_initialization.state_initializer import initialize_graph_state
from fabricpc.hopfield import multi_step_retrieve
from fabricpc.hopfield.benchmarks.frozen_energy import (
    HIDDEN_LAYERS,
    BenchmarkConfig,
    build_graph,
)
from fabricpc.nodes import JKUHopfieldLinear
from fabricpc.training import make_train_step


@pytest.mark.parametrize("steps", [1, 3])
def test_recall_and_gradients_match_raw_tied_jku_recurrence(steps):
    hidden = JKUHopfieldLinear(
        (2,),
        "hidden",
        num_patterns=3,
        retrieval_steps=steps,
        beta=1.5,
        hopfield_strength=0.4,
    )
    config = BenchmarkConfig(hidden_widths=(2, 2))
    graph = build_graph(2, 2, config, hidden1=hidden)
    info = graph.nodes["hidden"].node_info
    query = jnp.array([[0.7, 0.2], [-0.2, 0.6]])
    patterns = jnp.array([[1.0, 0.25], [0.3, 0.6], [-0.5, 0.75]])

    def reference(bank):
        state = query
        for _ in range(steps):
            state = jax.nn.softmax(1.5 * (state @ bank.T), axis=-1) @ bank
        return state

    def loss(latents, bank):
        return JKUHopfieldLinear.memory_energy(latents, bank, info).sum()

    expected = reference(patterns)
    np.testing.assert_allclose(
        loss(query, patterns), 0.2 * ((query - expected) ** 2).sum(), atol=1e-7
    )
    query_grad, bank_grad = jax.jit(jax.grad(loss, argnums=(0, 1)))(query, patterns)
    np.testing.assert_allclose(query_grad, 0.4 * (query - expected), atol=1e-7)
    reference_grad = jax.grad(lambda bank: 0.2 * ((query - reference(bank)) ** 2).sum())
    np.testing.assert_allclose(bank_grad, reference_grad(patterns), atol=1e-7)


def test_standard_pc_train_step_updates_both_lookup_tables(rng_key):
    config = BenchmarkConfig(
        hidden_widths=(4, 3), infer_steps=2, prototypes_per_class=2
    )
    structure = build_graph(3, 2, config, arm="jku")
    params = initialize_params(structure, rng_key)
    optimizer = optax.sgd(0.1)
    step = make_train_step(structure, optimizer)
    batch = {"x": jnp.array([[0.2, 0.9, 0.5], [0.7, 0.1, 0.3]]), "y": jnp.eye(2)}

    updated, _, metrics, _ = step(params, optimizer.init(params), batch, rng_key)

    assert np.isfinite(metrics["energy"])
    key = JKUHopfieldLinear.pattern_parameter
    for layer, width in zip(config.memory_layers, config.hidden_widths, strict=True):
        before = params.nodes[layer].weights[key]
        after = updated.nodes[layer].weights[key]
        assert before.shape == after.shape == (4, width)
        assert np.isfinite(after).all()
        assert not np.array_equal(before, after)


@pytest.mark.parametrize("memory_layers", [("hidden2",), HIDDEN_LAYERS])
def test_jku_recall_pulls_unclamped_hidden_states_during_pc(memory_layers, rng_key):
    config = BenchmarkConfig(
        hidden_widths=(4, 3),
        infer_steps=1,
        memory_layers=memory_layers,
        memory_strength=0.5,
        prototypes_per_class=2,
    )
    structure = build_graph(3, 2, config, arm="jku")
    control = build_graph(3, 2, replace(config, memory_strength=0.0), arm="jku")
    params = initialize_params(structure, rng_key)
    clamps = {"pixels": jnp.array([[0.2, 0.9, 0.5], [0.7, 0.1, 0.3]])}
    initial = initialize_graph_state(structure, 2, rng_key, clamps, params=params)
    after = run_inference(params, initial, clamps, structure)
    without_recall = run_inference(params, initial, clamps, control)

    for layer in HIDDEN_LAYERS:
        change = after.nodes[layer].z_latent - without_recall.nodes[layer].z_latent
        if layer in memory_layers:
            z = initial.nodes[layer].z_latent
            bank = params.nodes[layer].weights[JKUHopfieldLinear.pattern_parameter]
            recalled, _ = multi_step_retrieve(z, bank, beta=config.beta, num_updates=1)
            expected = config.eta_infer * config.memory_strength * (recalled - z)
            assert np.linalg.norm(expected) > 0
            np.testing.assert_allclose(change, expected, atol=1e-7)
        else:
            np.testing.assert_array_equal(change, jnp.zeros_like(change))
