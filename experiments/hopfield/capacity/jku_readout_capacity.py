"""Sweep beta and retrieval passes for the readout's hidden2 memory."""

if __package__:
    from .jku_capacity import main
else:
    from jku_capacity import main


if __name__ == "__main__":
    main("readout")
