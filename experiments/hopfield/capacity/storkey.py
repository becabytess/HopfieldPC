"""Train and evaluate FabricPC's symmetric Storkey memory layer."""

from __future__ import annotations

import jax
import optax

from fabricpc.core.inference import InferenceSGD, run_inference
from fabricpc.core.initializers import NormalInitializer
from fabricpc.core.topology import Edge
from fabricpc.graph_assembly import TaskMap, graph
from fabricpc.graph_initialization import initialize_params
from fabricpc.graph_initialization.state_initializer import initialize_graph_state
from fabricpc.nodes import IdentityNode, StorkeyHopfield
from fabricpc.training.trainer import make_train_step

if __package__:
    from .capacity_common import run, write_batches
else:
    from capacity_common import run, write_batches


def fit(patterns, _beta, args):
    width = patterns.shape[1]
    cue = IdentityNode(shape=(width,), name="cue")
    memory = StorkeyHopfield(
        shape=(width,),
        name="memory",
        hopfield_strength=0.25,
        weight_init=NormalInitializer(mean=0.0, std=0.01),
    )
    target = IdentityNode(shape=(width,), name="target")
    structure = graph(
        nodes=[cue, memory, target],
        edges=[
            Edge(source=cue, target=memory.slot("in")),
            Edge(source=memory, target=target.slot("in")),
        ],
        task_map=TaskMap(x=cue, y=target),
        inference=InferenceSGD(eta_infer=0.05, infer_steps=args.inference_steps),
    )
    key = jax.random.PRNGKey(args.seed)
    params = initialize_params(structure, key)
    optimizer = optax.adamw(0.001, weight_decay=0.1)
    state = optimizer.init(params)
    step = make_train_step(structure, optimizer)
    for index, (noisy, clean) in enumerate(write_batches(patterns, args)):
        params, state, _, _ = step(
            params, state, {"x": noisy, "y": clean}, jax.random.fold_in(key, index)
        )

    @jax.jit
    def recall(params, noisy):
        clamps = {"cue": noisy}
        initial = initialize_graph_state(
            structure, noisy.shape[0], key, clamps, params=params
        )
        settled = run_inference(params, initial, clamps, structure)
        return settled.nodes["memory"].z_latent

    return lambda noisy: recall(params, noisy)


def add_arguments(parser):
    def positive_int(value):
        count = int(value)
        if count < 1:
            raise ValueError("Inference steps must be positive.")
        return count

    parser.add_argument("--inference-steps", type=positive_int, default=20)


def main():
    run(
        "storkey", {"matrix": (fit, True)}, uses_beta=False, add_arguments=add_arguments
    )


if __name__ == "__main__":
    main()
