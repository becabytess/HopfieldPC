"""Download, verify, and split the datasets used by the capacity experiment."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import struct
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np


@dataclass(frozen=True)
class Dataset:
    mirrors: tuple[str, ...]
    files: dict[str, str]
    train_count: int = 60_000
    test_count: int = 10_000
    image_shape: tuple[int, int] = (28, 28)
    classes: int = 10
    validation_per_class: int = 500
    read_split: (
        Callable[[Path, str, int, tuple[int, int]], tuple[np.ndarray, np.ndarray]]
        | None
    ) = None


# Register dataset sources, checksums, and optional format-specific readers here.
DATASETS = {
    "fashion-mnist": Dataset(
        mirrors=(
            "https://storage.googleapis.com/tensorflow/tf-keras-datasets/",
            "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
        ),
        files={
            "train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
            "train-labels-idx1-ubyte.gz": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
            "t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
            "t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
        },
    ),
}
DEFAULT_CACHE = Path(os.environ.get("HOPFIELD_DATA_DIR", "data"))
SPLIT_SEED = 2025


def ensure_dataset(name: str, cache: Path, *, download: bool = True) -> Path:
    """Validate every local file and fetch any missing or invalid file."""
    spec = DATASETS[name]
    directory = cache / name
    for filename, expected in spec.files.items():
        path = directory / filename
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            continue
        if not download:
            raise ValueError(
                f"Missing or invalid dataset file {path}. Run dataset_loader."
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        errors = []
        for mirror in spec.mirrors:
            url = mirror + filename
            try:
                with urlopen(url, timeout=30) as response:
                    payload = response.read()
                if hashlib.sha256(payload).hexdigest() != expected:
                    raise ValueError("SHA-256 mismatch")
                with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                    stage = Path(stream.name)
                    try:
                        stream.write(payload)
                        stream.close()
                        stage.replace(path)
                    finally:
                        stage.unlink(missing_ok=True)
                break
            except (URLError, OSError, ValueError) as exc:
                errors.append(f"{url}: {exc}")
        else:
            raise RuntimeError(f"Could not download {filename}\n" + "\n".join(errors))
    return directory


def _read_idx(path, header):
    layout = struct.Struct(">" + "I" * len(header))
    payload = gzip.decompress(path.read_bytes())
    if len(payload) < layout.size or layout.unpack_from(payload) != header:
        raise ValueError(f"Unexpected IDX header in {path}")
    return np.frombuffer(payload, dtype=np.uint8, offset=layout.size)


def _read_split(directory, prefix, count, image_shape):
    images = _read_idx(
        directory / f"{prefix}-images-idx3-ubyte.gz", (2051, count, *image_shape)
    ).reshape(count, -1)
    labels = _read_idx(directory / f"{prefix}-labels-idx1-ubyte.gz", (2049, count))
    if labels.shape != (count,):
        raise ValueError(f"Unexpected {prefix} label count in {directory}")
    return images, labels


def _stratified(labels, classes, count, seed):
    rng = np.random.default_rng(seed)
    return np.sort(
        np.concatenate(
            [
                rng.choice(np.flatnonzero(labels == label), count, replace=False)
                for label in range(classes)
            ]
        )
    )


def load_dataset(name, cache, *, smoke=False, download=True):
    """Return train/validation/test arrays and a reproducible split fingerprint."""
    spec = DATASETS[name]
    directory = ensure_dataset(name, cache, download=download)
    read_split = spec.read_split or _read_split
    images, labels = read_split(directory, "train", spec.train_count, spec.image_shape)
    test_images, test_labels = read_split(
        directory, "t10k", spec.test_count, spec.image_shape
    )
    validation = _stratified(
        labels, spec.classes, spec.validation_per_class, SPLIT_SEED
    )
    train = np.setdiff1d(np.arange(spec.train_count), validation, assume_unique=True)
    test = np.arange(spec.test_count)
    if smoke:
        train = train[_stratified(labels[train], spec.classes, 8, SPLIT_SEED + 1)]
        validation = validation[
            _stratified(labels[validation], spec.classes, 4, SPLIT_SEED + 2)
        ]
        test = _stratified(test_labels, spec.classes, 4, SPLIT_SEED + 3)
    one_hot = np.eye(spec.classes, dtype=np.float32)
    datasets = {
        split: (x[indices].astype(np.float32) / np.float32(255), one_hot[y[indices]])
        for split, x, y, indices in (
            ("train", images, labels, train),
            ("validation", images, labels, validation),
            ("test", test_images, test_labels, test),
        )
    }
    fingerprint = hashlib.sha256(json.dumps(spec.files, sort_keys=True).encode())
    for indices in (train, validation, test):
        fingerprint.update(len(indices).to_bytes(8, "little"))
        fingerprint.update(np.asarray(indices, dtype="<i8").tobytes())
    return datasets, fingerprint.hexdigest()


def dataset_arguments(parser):
    parser.add_argument("--dataset", choices=DATASETS, default="fashion-mnist")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument(
        "--offline", action="store_true", help="Use verified cached files."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    dataset_arguments(parser)
    parser.add_argument(
        "--all", action="store_true", help="Verify every registered dataset."
    )
    args = parser.parse_args()
    for name in DATASETS if args.all else (args.dataset,):
        path = ensure_dataset(name, args.data_dir, download=not args.offline)
        print(f"{name}: verified {path}")


if __name__ == "__main__":
    main()
