"""Measure recall after the FabricPC EMA bank writes."""

from functools import partial

from fabricpc.hopfield import initialize_hopfield_ema, update_hopfield_ema

if __package__:
    from .capacity_common import run_adaptive
else:
    from capacity_common import run_adaptive


def main():
    run_adaptive(
        "ema",
        initialize=initialize_hopfield_ema,
        update=partial(update_hopfield_ema, alpha=0.25),
    )


if __name__ == "__main__":
    main()
