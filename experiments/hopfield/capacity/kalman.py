"""Measure recall after the FabricPC Kalman bank writes."""

from functools import partial

from fabricpc.hopfield import initialize_hopfield_kalman, update_hopfield_kalman

if __package__:
    from .capacity_common import run_adaptive
else:
    from capacity_common import run_adaptive


def main():
    run_adaptive(
        "kalman",
        initialize=initialize_hopfield_kalman,
        update=partial(update_hopfield_kalman, process_noise=0.25, noise_floor=1.0),
    )


if __name__ == "__main__":
    main()
