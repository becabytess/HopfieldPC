"""Shared capacity protocol, paired corruption streams, and recall scoring."""

from __future__ import annotations

import argparse
import csv
import json
import math
from functools import partial
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

import jax
import jax.numpy as jnp
import numpy as np

from fabricpc.hopfield import multi_step_retrieve
from fabricpc.hopfield.benchmarks.frozen_energy import _fingerprint

if __package__:
    from .run_config import run_arguments, run_directory
else:
    from run_config import run_arguments, run_directory

SIZES = (16, 40, 64, 128, 256, 1000, 4000, 10_000, 25_000, 55_000)
BETAS = (2.0, 10.0, 20.0, 50.0, 100.0)
RETRIEVAL_STEPS = (1, 2, 3)
SOURCES = ("random", "encoder")
DEFAULT_ERROR_THRESHOLD = 0.05
DEFAULT_COSINE_TOLERANCE = 0.02
FIELDS = (
    "method",
    "variant",
    "source",
    "seed",
    "dimension",
    "n",
    "beta",
    "noise",
    "query_id",
    "separation",
    "miss",
    "cosine_error",
    "write_epochs",
    "write_batch_size",
    "retrieval_steps",
    "inference_steps",
    "write_beta",
    "write_retrieval_steps",
    "pool_sha256",
    "probe_sha256",
)


def normalize(rows):
    lengths = np.linalg.norm(rows, axis=-1, keepdims=True)
    if np.any(lengths == 0) or not np.isfinite(lengths).all():
        raise ValueError("Patterns and queries must have finite, nonzero norms.")
    return np.asarray(rows / lengths, dtype=np.float32)


def corrupt(patterns, noise, rng):
    perturbation = rng.standard_normal(patterns.shape, dtype=np.float32)
    return normalize(patterns + perturbation * (noise / math.sqrt(patterns.shape[1])))


def write_batches(patterns, args):
    """Pairs for memory writes, with a noise stream independent of evaluation."""
    for epoch in range(args.write_epochs):
        rng = np.random.default_rng([args.seed, 3, len(patterns), epoch])
        order = rng.permutation(len(patterns))
        for start in range(0, len(order), args.write_batch_size):
            clean = patterns[order[start : start + args.write_batch_size]]
            yield corrupt(clean, args.noise, rng), clean


@partial(jax.jit, static_argnames=("beta", "steps"))
def recall_softmax(query, memory, *, beta, steps):
    recalled, _ = multi_step_retrieve(query, memory, beta=beta, num_updates=steps)
    return recalled


def softmax_reader(memory, beta, *, steps=1):
    return partial(recall_softmax, memory=jnp.asarray(memory), beta=beta, steps=steps)


def fit_adaptive_bank(patterns, args, *, initialize, update):
    memory = initialize(patterns)
    step = jax.jit(update)
    for noisy, _ in write_batches(patterns, args):
        memory = step(memory, noisy)
    expected = args.write_epochs * math.ceil(len(patterns) / args.write_batch_size)
    if int(memory.version) != expected:
        raise RuntimeError("The adaptive bank failed to commit one or more writes.")
    return memory.memory


def run_adaptive(method, *, initialize, update):
    def read(bank, beta, _args):
        return softmax_reader(bank, beta)

    fit = partial(fit_adaptive_bank, initialize=initialize, update=update)
    run(method, {"adapted": (read, True)}, prepare=fit)


@jax.jit
def separation(patterns, target_ids):
    scores = patterns[target_ids] @ patterns.T
    scores = scores.at[jnp.arange(len(target_ids)), target_ids].set(-jnp.inf)
    return jnp.clip(1 - jnp.max(scores, axis=-1), 0, 2)


@jax.jit
def score(patterns, target_ids, recalled):
    magnitude = jnp.linalg.norm(recalled, axis=-1, keepdims=True)
    directions = recalled / jnp.where(magnitude > 0, magnitude, 1)
    predicted = jnp.argmax(directions @ patterns.T, axis=-1)
    similarity = jnp.sum(patterns[target_ids] * directions, axis=-1)
    missed = (predicted != target_ids) | (magnitude[:, 0] == 0)
    return missed, jnp.clip(1 - similarity, 0, 2)


def load_pattern_pool(source, args, directory, max_size):
    rng = np.random.default_rng([args.seed, 0])
    if source == "random":
        rows = rng.standard_normal((max_size, args.dimension), dtype=np.float32)
    else:
        manifest = json.loads((directory / "encoder_manifest.json").read_text())
        features = np.load(directory / "encoder_features.npy", allow_pickle=False)
        if list(features.shape) != manifest["shape"] or (
            _fingerprint([features]) != manifest["features_sha256"]
        ):
            raise ValueError("Encoder features do not match the saved manifest.")
        if len(features) < max_size or features.shape[1] != args.dimension:
            raise ValueError(
                f"Need at least {max_size} encoder features of width {args.dimension}; "
                f"found shape {features.shape}. Train the matching encoder or adjust the sweep."
            )
        rows = features[rng.permutation(len(features))[:max_size]]
    return normalize(rows)


def _probes(patterns, cue_pool, order, args):
    targets = order[order < len(patterns)][: args.queries]
    cues = cue_pool[targets]
    bank = jnp.asarray(patterns)
    probes = []
    for start in range(0, len(targets), args.query_batch_size):
        batch = slice(start, start + args.query_batch_size)
        ids = targets[batch]
        probes.append((ids, cues[batch], np.asarray(separation(bank, ids))))
    return bank, probes, _fingerprint([targets, cues])


def run(
    method,
    variants,
    *,
    uses_beta=True,
    add_arguments=None,
    prepare=None,
    retrieval_sweep=False,
):
    args = sweep_arguments(
        method,
        uses_beta=uses_beta,
        add_arguments=add_arguments,
        retrieval_sweep=retrieval_sweep,
    )
    directory = run_directory(args)
    return run_sweep(method, variants, args, directory, directory, prepare=prepare)


def sweep_arguments(
    method, *, uses_beta=True, add_arguments=None, retrieval_sweep=False, width=None
):
    parser = argparse.ArgumentParser(description=f"Run the {method} capacity sweep.")
    run_arguments(parser)
    parser.add_argument("--sources", nargs="+", choices=SOURCES, default=SOURCES)
    parser.add_argument("--sizes", type=int, nargs="+")
    parser.add_argument("--betas", type=float, nargs="+")
    if retrieval_sweep:
        parser.add_argument(
            "--retrieval-steps",
            type=int,
            nargs="+",
            default=RETRIEVAL_STEPS,
            help="Read passes to sweep independently of the PC inference budget.",
        )
    if width is None:
        parser.add_argument("--dimension", type=int, default=64)
    else:
        parser.set_defaults(dimension=width)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--noise", type=float, default=0.35)
    parser.add_argument("--queries", type=int, default=1024)
    parser.add_argument("--query-batch-size", type=int, default=128)
    parser.add_argument("--write-epochs", type=int, default=1)
    parser.add_argument("--write-batch-size", type=int, default=16)
    if add_arguments is not None:
        add_arguments(parser)
    args = parser.parse_args()
    sizes = sorted(set(args.sizes or ((8, 40, 80) if args.smoke else SIZES)))
    betas = sorted(set(args.betas or ((2.0, 20.0) if args.smoke else BETAS)))
    step_counts = (
        sorted(set(args.retrieval_steps))
        if retrieval_sweep
        else [1 if uses_beta else 0]
    )
    if (
        sizes[0] < 2
        or args.seed < 0
        or min(
            args.dimension,
            args.queries,
            args.query_batch_size,
            args.write_epochs,
            args.write_batch_size,
        )
        < 1
        or not math.isfinite(args.noise)
        or args.noise < 0
        or any(not math.isfinite(beta) or beta <= 0 for beta in betas)
        or (retrieval_sweep and step_counts[0] < 1)
    ):
        parser.error("Sizes must be at least 2; counts and betas must be positive.")
    if not uses_beta:
        if args.betas is not None:
            parser.error(f"{method} has no softmax inverse temperature.")
        betas = [None]

    args.sizes, args.betas, args.step_counts = sizes, betas, step_counts
    return args


def run_sweep(method, variants, args, input_dir, output_dir, *, prepare=None):
    results = output_dir / "recall"
    results.mkdir(parents=True, exist_ok=True)
    path = results / f"{method}_seed{args.seed}.csv"
    with NamedTemporaryFile(mode="w", dir=results, newline="", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            for source in dict.fromkeys(args.sources):
                pool = load_pattern_pool(source, args, input_dir, args.sizes[-1])
                priority = np.random.default_rng([args.seed, 1]).random(len(pool))
                order = np.argsort(priority)
                cue_pool = corrupt(
                    pool, args.noise, np.random.default_rng([args.seed, 2])
                )
                for n in args.sizes:
                    patterns = pool[:n]
                    pool_hash = _fingerprint([patterns])
                    bank, probes, probe_hash = _probes(patterns, cue_pool, order, args)
                    memory = patterns if prepare is None else prepare(patterns, args)
                    for beta, steps in product(args.betas, args.step_counts):
                        settings = argparse.Namespace(
                            **{**vars(args), "retrieval_steps": steps}
                        )
                        for variant, (fit, writes) in variants.items():
                            reader = fit(memory, beta, settings)
                            wrong_ids = failed_queries = count = 0
                            pc_steps = (
                                getattr(args, "inference_steps", 0) if writes else 0
                            )
                            for ids, cues, gaps in probes:
                                recalled = reader(cues)
                                misses, cosine_errors = jax.device_get(
                                    score(bank, ids, recalled)
                                )
                                if not np.isfinite(cosine_errors).all():
                                    raise FloatingPointError(
                                        f"Nonfinite recall for {method} at N={n}"
                                    )
                                count += len(ids)
                                wrong_ids += np.count_nonzero(misses)
                                failed_queries += np.count_nonzero(
                                    misses | (cosine_errors > DEFAULT_COSINE_TOLERANCE)
                                )
                                writer.writerows(
                                    (
                                        method,
                                        variant,
                                        source,
                                        args.seed,
                                        args.dimension,
                                        n,
                                        beta if beta is not None else "N/A",
                                        args.noise,
                                        target,
                                        gap,
                                        int(miss),
                                        cosine_error,
                                        args.write_epochs if writes else 0,
                                        args.write_batch_size if writes else 0,
                                        steps,
                                        pc_steps,
                                        getattr(args, "write_beta", "")
                                        if writes
                                        else "",
                                        getattr(args, "write_retrieval_steps", "")
                                        if writes
                                        else "",
                                        pool_hash,
                                        probe_hash,
                                    )
                                    for target, gap, miss, cosine_error in zip(
                                        ids, gaps, misses, cosine_errors, strict=True
                                    )
                                )
                            beta_label = beta if beta is not None else "N/A"
                            print(
                                f"{method}/{variant} {source} N={n} beta={beta_label} "
                                f"passes={steps or 'N/A'} retrieval_error={failed_queries / count:.2%} "
                                f"wrong_id={wrong_ids / count:.2%}",
                                flush=True,
                            )
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return path
