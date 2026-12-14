"""Update the shared tuned-settings JSON without dropping model selections."""

import json
from contextlib import contextmanager

from fabricpc.hopfield.benchmarks.fabricpc_tuning import _write_json

if __package__:
    from .baseline_mnist_training import lock_training_log
else:
    from baseline_mnist_training import lock_training_log


@contextmanager
def edit_tuned_settings(path):
    with path.with_name(".best_tuned_values.lock").open("a") as lock:
        lock_training_log(lock)
        saved = json.loads(path.read_text()) if path.is_file() else {}
        yield saved
        _write_json(path, saved)
