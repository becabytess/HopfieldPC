"""Train the JKU hidden-state attractor with the shared tuned settings."""

if __package__:
    from .jku_training import main
else:
    from jku_training import main


if __name__ == "__main__":
    main(variant="hidden_state_attractor")
