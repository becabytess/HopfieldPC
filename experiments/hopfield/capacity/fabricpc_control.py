"""Score the corrupted latent directly with the FabricPC memory disabled."""

if __package__:
    from .capacity_common import run
else:
    from capacity_common import run


def fit(_patterns, _beta, _args):
    return lambda cue: cue


def main():
    run("fabricpc", {"memory_off": (fit, False)}, uses_beta=False)


if __name__ == "__main__":
    main()
