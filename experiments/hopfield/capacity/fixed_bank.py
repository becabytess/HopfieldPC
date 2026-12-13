"""Measure the modern Hopfield reader with clean frozen patterns."""

if __package__:
    from .capacity_common import run, softmax_reader
else:
    from capacity_common import run, softmax_reader


def fit(patterns, beta, _args):
    return softmax_reader(patterns, beta)


def main():
    run("fixed", {"frozen": (fit, False)})


if __name__ == "__main__":
    main()
