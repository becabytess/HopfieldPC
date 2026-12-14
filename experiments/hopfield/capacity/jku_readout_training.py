"""Train the JKU readout with the shared tuned settings."""

if __package__:
    from .jku_training import main
else:
    from jku_training import main


if __name__ == "__main__":
    main(variant="readout")
