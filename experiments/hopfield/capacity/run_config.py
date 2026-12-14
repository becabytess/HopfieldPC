"""Default output locations and training budget for the capacity experiment."""

from pathlib import Path

OUTPUT_ROOT = Path(__file__).resolve().parents[3] / "outputs" / "hopfield_capacity"
FULL_RUN_DIR = OUTPUT_ROOT / "fashion_full"
SMOKE_RUN_DIR = OUTPUT_ROOT / "fashion_smoke"
JKU_WARMUP_EPOCHS = 1
JKU_PROTOTYPE_COUNT = 40
JKU_PROTOTYPE_CANDIDATE_LIMIT = 2048
JKU_PROTOTYPE_SEEDING = "kmeans++"
JKU_TUNING_VARIANT = "hidden_state_attractor"
FULL_TRAINING_EPOCHS = 50
SMOKE_TRAINING_EPOCHS = JKU_WARMUP_EPOCHS + 1
FULL_INFERENCE_STEPS = 12
SMOKE_INFERENCE_STEPS = 2
PROGRESS_BATCH_INTERVAL = 500
JKU_VARIANTS = {
    "readout": ("hidden2",),
    "hidden_state_attractor": ("hidden1", "hidden2"),
}


def inference_steps(smoke):
    return SMOKE_INFERENCE_STEPS if smoke else FULL_INFERENCE_STEPS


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
