"""Compare JKU frozen and AdamW-trained lookup tables."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import optax

from fabricpc.graph_assembly import TaskMap, graph
from fabricpc.core.inference import InferenceSGD
from fabricpc.core.topology import Edge
from fabricpc.nodes import IdentityNode, JKUHopfieldLinear

if __package__:
    from .capacity_common import run, softmax_reader, write_batches
else:
    from capacity_common import run, softmax_reader, write_batches


def fit_frozen(patterns, beta, args):
    return softmax_reader(patterns, beta, steps=args.retrieval_steps)


def train_table(patterns, beta, steps, args):
    count, width = patterns.shape
    source = IdentityNode(shape=(width,), name="cue")
    layer = JKUHopfieldLinear(
        shape=(width,),
        name="memory",
        num_patterns=count,
        beta=beta,
        retrieval_steps=steps,
        hopfield_strength=0.25,
    )
    structure = graph(
        nodes=[source, layer],
        edges=[Edge(source=source, target=layer.slot("in"))],
        task_map=TaskMap(x=source, y=layer),
        inference=InferenceSGD(infer_steps=1),
    )
    info = structure.nodes["memory"].node_info
    optimizer = optax.adamw(0.0001, weight_decay=0.1)

    def loss(table, noisy):
        return jnp.mean(JKUHopfieldLinear.memory_energy(noisy, table, info))

    @jax.jit
    def step(table, state, noisy):
        updates, state = optimizer.update(jax.grad(loss)(table, noisy), state, table)
        return optax.apply_updates(table, updates), state

    table = jnp.asarray(patterns)
    state = optimizer.init(table)
    for noisy, _ in write_batches(patterns, args):
        table, state = step(table, state, noisy)
    return table


def fit_trained(patterns, beta, args):
    table = train_table(patterns, beta, args.retrieval_steps, args)
    return softmax_reader(table, beta, steps=args.retrieval_steps)


JKU_READERS = {"frozen": (fit_frozen, False), "trained": (fit_trained, True)}


def main():
    run("jku", JKU_READERS, retrieval_sweep=True)


if __name__ == "__main__":
    main()
