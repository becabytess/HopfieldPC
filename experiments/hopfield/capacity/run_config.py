"""Default output locations and training budget for the capacity experiment."""

from pathlib import Path

OUTPUT_ROOT = Path(__file__).resolve().parents[3] / "outputs" / "hopfield_capacity"
FULL_RUN_DIR = OUTPUT_ROOT / "fashion_full"
SMOKE_RUN_DIR = OUTPUT_ROOT / "fashion_smoke"
FULL_TRAINING_EPOCHS = 100
SMOKE_TRAINING_EPOCHS = 1


def run_arguments(parser):
    parser.add_argument(
        "--smoke", action="store_true", help="Use the smoke experiment."
    )
    parser.add_argument(
        "--run-dir", type=Path, help="Override the configured run directory."
    )


def run_directory(args):
    if args.run_dir is not None:
        return args.run_dir
    return SMOKE_RUN_DIR if args.smoke else FULL_RUN_DIR
