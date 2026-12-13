"""Plot the capacity sweeps and report the largest tested N below the cutoff."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict

import numpy as np
import plotly.graph_objects as go
from plotly.colors import qualitative
from plotly.subplots import make_subplots

if __package__:
    from .run_config import run_arguments, run_directory
else:
    from run_config import run_arguments, run_directory


def _mean(records):
    return sum(record[1] for record in records) / len(records)


def read_results(directory):
    groups = defaultdict(lambda: defaultdict(list))
    patterns = {}
    protocols = set()
    write_protocols = {}
    for path in sorted(directory.glob("*_seed*.csv")):
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                n = int(row["n"])
                source, seed = row["source"], int(row["seed"])
                protocols.add((row["dimension"], row["noise"]))
                pool = patterns.setdefault((source, seed, n), row["pool_sha256"])
                if pool != row["pool_sha256"]:
                    raise ValueError(
                        f"Incompatible target patterns in {path} at N={n}."
                    )
                group = (row["method"], row["variant"], source, row["beta"])
                protocol = tuple(
                    row[name]
                    for name in ("write_epochs", "write_batch_size", "retrieval_steps")
                )
                if write_protocols.setdefault(group, protocol) != protocol:
                    raise ValueError(f"Incompatible method settings in {path}.")
                groups[group][n].append((float(row["separation"]), int(row["miss"])))
    if not groups:
        raise ValueError(f"No recall results in {directory}")
    if len(protocols) != 1:
        raise ValueError(
            "Plot results with the same dimension and corruption strength."
        )
    return groups, protocols.pop()


def write_summary(path, groups, threshold):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "method",
                "variant",
                "source",
                "beta",
                "largest_n_below_threshold",
                "error_rate_at_largest_n",
                "max_tested_n",
                "threshold",
            ]
        )
        for group, sizes in groups.items():
            passing = [n for n, records in sizes.items() if _mean(records) < threshold]
            largest = max(passing, default=None)
            writer.writerow(
                [
                    *group,
                    largest,
                    _mean(sizes[largest]) if largest is not None else "",
                    max(sizes),
                    threshold,
                ]
            )


def _label(group):
    method, variant, _, beta = group
    return f"{method} {variant} · β={beta}"


def _bin_errors(groups, source, n):
    gaps = [
        gap
        for group, sizes in groups.items()
        if group[2] == source and n in sizes
        for gap, _ in sizes[n]
    ]
    if not gaps:
        return
    edges = np.unique(np.quantile(gaps, np.linspace(0, 1, 9)))[1:-1]
    for group, sizes in groups.items():
        if group[2] != source or n not in sizes:
            continue
        values, misses = np.asarray(sizes[n]).T
        bins = np.searchsorted(edges, values, side="right")
        x, y, counts = [], [], []
        for index in np.unique(bins):
            mask = bins == index
            x.append(values[mask].mean())
            y.append(misses[mask].mean())
            counts.append(mask.sum())
        yield group, x, y, counts


def plot(groups, settings, directory, threshold):
    dimension, noise = settings
    subtitle = f"d={dimension} · corruption strength={noise}"
    sources = sorted({group[2] for group in groups})
    labels = sorted({_label(group) for group in groups})
    colors = {
        name: qualitative.Dark24[index % len(qualitative.Dark24)]
        for index, name in enumerate(labels)
    }
    by_size = make_subplots(rows=1, cols=len(sources), subplot_titles=sources)
    by_gap = make_subplots(rows=1, cols=len(sources), subplot_titles=sources)
    values = sorted({n for sizes in groups.values() for n in sizes})
    gap_trace_sizes = []

    for column, source in enumerate(sources, start=1):
        for group, sizes in groups.items():
            if group[2] != source:
                continue
            ns = sorted(sizes)
            label = _label(group)
            by_size.add_trace(
                go.Scatter(
                    x=ns,
                    y=[_mean(sizes[n]) for n in ns],
                    mode="lines+markers",
                    name=label,
                    line={"color": colors[label]},
                    customdata=[len(sizes[n]) for n in ns],
                    hovertemplate="N=%{x:,}<br>Error=%{y:.2%}<br>Queries=%{customdata:,}",
                ),
                row=1,
                col=column,
            )
        for n in values:
            for group, x, y, counts in _bin_errors(groups, source, n):
                label = _label(group)
                by_gap.add_trace(
                    go.Scatter(
                        x=x,
                        y=y,
                        mode="lines+markers",
                        name=label,
                        line={"color": colors[label]},
                        visible=n == values[-1],
                        customdata=counts,
                        hovertemplate="Separation=%{x:.4g}<br>Error=%{y:.2%}<br>Queries=%{customdata:,}",
                    ),
                    row=1,
                    col=column,
                )
                gap_trace_sizes.append(n)
    by_size.update_xaxes(type="log", title_text="Stored patterns (N)")
    by_gap.update_xaxes(title_text="Cosine distance to closest competing pattern")
    for figure, title, filename in (
        (
            by_size,
            f"Retrieval error by capacity · {subtitle}",
            "error_by_capacity.html",
        ),
        (
            by_gap,
            f"Retrieval error by pattern separation · {subtitle}",
            "error_by_separation.html",
        ),
    ):
        figure.update_yaxes(
            title_text="Retrieval error", tickformat=".0%", range=[0, 1.02]
        )
        figure.add_hline(y=threshold, line_dash="dash", line_color="#555555")
        figure.update_layout(title=title, template="plotly_white")
        if figure is by_gap:
            figure.update_layout(
                updatemenus=[
                    {
                        "active": len(values) - 1,
                        "y": 1.18,
                        "buttons": [
                            {
                                "label": f"N={n:,}",
                                "method": "update",
                                "args": [
                                    {"visible": [size == n for size in gap_trace_sizes]}
                                ],
                            }
                            for n in values
                        ],
                    }
                ]
            )
        figure.write_html(directory / filename, include_plotlyjs=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    run_arguments(parser)
    parser.add_argument("--threshold", type=float, default=0.05)
    args = parser.parse_args()
    directory = run_directory(args)
    if not math.isfinite(args.threshold) or not 0 < args.threshold <= 1:
        parser.error("--threshold must be in (0, 1]")
    groups, settings = read_results(directory / "recall")
    write_summary(directory / "capacity_summary.csv", groups, args.threshold)
    plot(groups, settings, directory, args.threshold)
    print(f"Wrote capacity summary and plots to {directory}")


if __name__ == "__main__":
    main()
