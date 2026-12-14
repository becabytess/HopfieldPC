"""Measure plain FabricPC recall and the unchanged noisy cue."""

from fabricpc.core.activations import TanhActivation
from fabricpc.core.initializers import NormalInitializer
from fabricpc.nodes import Linear

if __package__:
    from .capacity_common import run
    from .pc_recall import add_arguments, fit_pc_layer
else:
    from capacity_common import run
    from pc_recall import add_arguments, fit_pc_layer


def fit_cue(_patterns, _beta, _args):
    return lambda cue: cue


def fit_baseline(patterns, _beta, args):
    layer = Linear(
        shape=(patterns.shape[1],),
        name="memory",
        activation=TanhActivation(),
        use_bias=False,
        weight_init=NormalInitializer(mean=0.0, std=0.01),
    )
    return fit_pc_layer(patterns, args, layer)


def main():
    run(
        "fabricpc",
        {"linear": (fit_baseline, True), "memory_off": (fit_cue, False)},
        uses_beta=False,
        add_arguments=add_arguments,
    )


if __name__ == "__main__":
    main()
