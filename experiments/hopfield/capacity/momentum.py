"""Measure recall after the FabricPC momentum bank writes."""

from functools import partial

from fabricpc.hopfield import initialize_hopfield_momentum, update_hopfield_momentum

if __package__:
    from .capacity_common import run_adaptive
else:
    from capacity_common import run_adaptive


def main():
    run_adaptive(
        "momentum",
        initialize=initialize_hopfield_momentum,
        update=partial(update_hopfield_momentum, gamma=0.5),
    )


if __name__ == "__main__":
    main()
