"""Sweep beta and retrieval passes for both hidden-state memories."""

if __package__:
    from .jku_capacity import main
else:
    from jku_capacity import main


if __name__ == "__main__":
    main("hidden_state_attractor")
