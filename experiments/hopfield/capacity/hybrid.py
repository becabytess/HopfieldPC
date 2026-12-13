"""Measure recall after the FabricPC hybrid bank writes."""

from functools import partial

from fabricpc.hopfield import initialize_hopfield_hybrid, update_hopfield_hybrid

if __package__:
    from .capacity_common import run_adaptive
else:
    from capacity_common import run_adaptive


def main():
    run_adaptive(
        "hybrid",
        initialize=initialize_hopfield_hybrid,
        update=partial(
            update_hopfield_hybrid, gamma=0.5, process_noise=0.25, noise_floor=1.0
        ),
    )


if __name__ == "__main__":
    main()
