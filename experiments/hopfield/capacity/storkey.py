"""Train and evaluate FabricPC's symmetric Storkey memory layer."""

from fabricpc.core.activations import TanhActivation
from fabricpc.core.initializers import NormalInitializer
from fabricpc.nodes import StorkeyHopfield

if __package__:
    from .capacity_common import run
    from .pc_recall import add_arguments, fit_pc_layer
else:
    from capacity_common import run
    from pc_recall import add_arguments, fit_pc_layer


def fit(patterns, _beta, args):
    memory = StorkeyHopfield(
        shape=(patterns.shape[1],),
        name="memory",
        hopfield_strength=0.25,
        activation=TanhActivation(),
        weight_init=NormalInitializer(mean=0.0, std=0.01),
    )
    return fit_pc_layer(patterns, args, memory)


def main():
    run(
        "storkey", {"matrix": (fit, True)}, uses_beta=False, add_arguments=add_arguments
    )


if __name__ == "__main__":
    main()
