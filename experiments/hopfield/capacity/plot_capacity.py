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
    from .capacity_common import DEFAULT_COSINE_TOLERANCE, DEFAULT_ERROR_THRESHOLD
    from .run_config import run_arguments, run_directory
else:
    from capacity_common import DEFAULT_COSINE_TOLERANCE, DEFAULT_ERROR_THRESHOLD
    from run_config import run_arguments, run_directory


def _mean(records):
    return sum(record[1] for record in records) / len(records)


def read_results(directory, cosine_tolerance, *, seed=None):
    groups = defaultdict(lambda: defaultdict(list))
    patterns = {}
    protocols = set()
    write_protocols = {}
    pattern = "*_seed*.csv" if seed is None else f"*_seed{seed}.csv"
    for path in sorted(directory.glob(pattern)):
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                n = int(row["n"])
                source, seed = row["source"], int(row["seed"])
                protocols.add((row["dimension"], row["noise"]))
                if "probe_sha256" not in row:
                    raise ValueError(f"Rerun the capacity sweep to refresh {path}.")
                paired = (row["pool_sha256"], row["probe_sha256"])
                if patterns.setdefault((source, seed, n), paired) != paired:
                    raise ValueError(
                        f"Incompatible patterns or queries in {path} at N={n}."
                    )
                beta = row["beta"]
                has_retrieval = beta != "N/A"
                passes = row["retrieval_steps"] if has_retrieval else "N/A"
                group = (row["method"], row["variant"], source, beta, passes)
                pc_steps = row.get(
                    "inference_steps", "0" if has_retrieval else row["retrieval_steps"]
                )
                protocol = (
                    row["write_epochs"],
                    row["write_batch_size"],
                    pc_steps,
                    row.get("write_beta", ""),
                    row.get("write_retrieval_steps", ""),
                )
                if write_protocols.setdefault(group, protocol) != protocol:
                    raise ValueError(f"Incompatible method settings in {path}.")
                wrong_id = int(row["miss"])
                cosine_error = float(row["cosine_error"])
                failed = wrong_id or cosine_error > cosine_tolerance
                groups[group][n].append(
                    (float(row["separation"]), int(failed), wrong_id, cosine_error)
                )
    if not groups:
        raise ValueError(f"No recall results in {directory}")
    if len(protocols) != 1:
        raise ValueError(
            "Plot results with the same dimension and corruption strength."
        )
    return groups, protocols.pop()


def write_summary(path, groups, settings, threshold, cosine_tolerance):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "method",
                "variant",
                "source",
                "beta",
                "retrieval_steps",
                "largest_n_below_threshold",
                "error_rate_at_largest_n",
                "queries_at_largest_n",
                "max_tested_n",
                "error_rate_at_max_n",
                "threshold",
                "cosine_tolerance",
                "dimension",
                "noise",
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
                    len(sizes[largest]) if largest is not None else "",
                    max(sizes),
                    _mean(sizes[max(sizes)]),
                    threshold,
                    cosine_tolerance,
                    *settings,
                ]
            )


def write_curves(path, groups, settings, cosine_tolerance):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "method",
                "variant",
                "source",
                "beta",
                "retrieval_steps",
                "n",
                "queries",
                "retrieval_error",
                "wrong_id_rate",
                "mean_cosine_error",
                "cosine_tolerance",
                "dimension",
                "noise",
            ]
        )
        for group, sizes in sorted(groups.items()):
            for n, records in sorted(sizes.items()):
                writer.writerow(
                    [
                        *group,
                        n,
                        len(records),
                        _mean(records),
                        sum(row[2] for row in records) / len(records),
                        sum(row[3] for row in records) / len(records),
                        cosine_tolerance,
                        *settings,
                    ]
                )


def _label(group):
    method, variant, _, beta, passes = group
    label = f"{method} {variant} · β={beta}"
    return label if passes == "N/A" else f"{label} · passes={passes}"


def _bin_errors(groups, source, n):
    gaps = [
        gap
        for group, sizes in groups.items()
        if group[2] == source and n in sizes
        for gap, *_ in sizes[n]
    ]
    if not gaps:
        return
    edges = np.unique(np.quantile(gaps, np.linspace(0, 1, 9)))[1:-1]
    for group, sizes in groups.items():
        if group[2] != source or n not in sizes:
            continue
        values, misses = np.asarray(sizes[n])[:, :2].T
        bins = np.searchsorted(edges, values, side="right")
        x, y, counts = [], [], []
        for index in np.unique(bins):
            mask = bins == index
            x.append(values[mask].mean())
            y.append(misses[mask].mean())
            counts.append(mask.sum())
        yield group, x, y, counts


def _add_n_selector(figure, trace_sizes):
    values = sorted(set(trace_sizes))
    if not values:
        return
    largest = values[-1]
    for trace, n in zip(figure.data, trace_sizes, strict=True):
        trace.visible = n == largest
    figure.update_layout(
        updatemenus=[
            {
                "active": len(values) - 1,
                "y": 1.18,
                "buttons": [
                    {
                        "label": f"N={n:,}",
                        "method": "update",
                        "args": [{"visible": [size == n for size in trace_sizes]}],
                    }
                    for n in values
                ],
            }
        ]
    )


def _style(figure, title, threshold):
    figure.update_yaxes(title_text="Retrieval error", tickformat=".0%", range=[0, 1.02])
    figure.add_hline(y=threshold, line_dash="dash", line_color="#555555")
    figure.update_layout(title=title, template="plotly_white")


def _plot_setting(groups, directory, subtitle, threshold, *, sweep_beta):
    series = defaultdict(list)
    for (method, variant, source, beta, passes), sizes in groups.items():
        if beta == "N/A":
            continue
        x = float(beta) if sweep_beta else int(passes)
        fixed = f"passes={passes}" if sweep_beta else f"β={beta}"
        label = f"{method} {variant} · {fixed}"
        for n, records in sizes.items():
            series[source, n, label].append((x, _mean(records), len(records)))
    series = {key: points for key, points in series.items() if len(points) > 1}
    if not series:
        return
    sources = sorted({key[0] for key in series})
    labels = sorted({key[2] for key in series})
    colors = {
        label: qualitative.Dark24[index % len(qualitative.Dark24)]
        for index, label in enumerate(labels)
    }
    figure = make_subplots(rows=1, cols=len(sources), subplot_titles=sources)
    trace_sizes = []
    legend_entries = set()
    for (source, n, label), points in sorted(series.items()):
        x, y, counts = zip(*sorted(points), strict=True)
        legend_key = (n, label)
        figure.add_trace(
            go.Scatter(
                x=x,
                y=y,
                customdata=counts,
                mode="lines+markers",
                name=label,
                line={"color": colors[label]},
                legendgroup=f"{n}:{label}",
                showlegend=legend_key not in legend_entries,
                hovertemplate="%{x:g}<br>Error=%{y:.2%}<br>Queries=%{customdata:,}",
            ),
            row=1,
            col=sources.index(source) + 1,
        )
        trace_sizes.append(n)
        legend_entries.add(legend_key)
    if sweep_beta:
        figure.update_xaxes(type="log", title_text="Inverse temperature β")
        title, name = "inverse temperature β", "error_by_beta.html"
    else:
        figure.update_xaxes(title_text="Retrieval passes", dtick=1)
        title, name = "retrieval passes", "error_by_retrieval_steps.html"
    _style(figure, f"Retrieval error by {title} · {subtitle}", threshold)
    _add_n_selector(figure, trace_sizes)
    figure.write_html(directory / name, include_plotlyjs=True)


def plot(groups, settings, directory, threshold, cosine_tolerance):
    dimension, noise = settings
    subtitle = f"d={dimension} · noise={noise} · cosine tolerance={cosine_tolerance:g}"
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
    by_size.update_xaxes(type="log", title_text="Target patterns (N)")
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
        _style(figure, title, threshold)
        if figure is by_gap:
            _add_n_selector(figure, gap_trace_sizes)
        figure.write_html(directory / filename, include_plotlyjs=True)
    _plot_setting(groups, directory, subtitle, threshold, sweep_beta=True)
    _plot_setting(groups, directory, subtitle, threshold, sweep_beta=False)


def write_report(
    directory,
    *,
    seed=None,
    threshold=DEFAULT_ERROR_THRESHOLD,
    cosine_tolerance=DEFAULT_COSINE_TOLERANCE,
):
    groups, settings = read_results(directory / "recall", cosine_tolerance, seed=seed)
    write_summary(
        directory / "capacity_summary.csv",
        groups,
        settings,
        threshold,
        cosine_tolerance,
    )
    write_curves(directory / "capacity_curves.csv", groups, settings, cosine_tolerance)
    plot(groups, settings, directory, threshold, cosine_tolerance)
    print(f"Wrote capacity summary and plots to {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    run_arguments(parser)
    parser.add_argument("--seed", type=int, help="Plot one seed's results.")
    parser.add_argument("--threshold", type=float, default=DEFAULT_ERROR_THRESHOLD)
    parser.add_argument(
        "--cosine-tolerance", type=float, default=DEFAULT_COSINE_TOLERANCE
    )
    args = parser.parse_args()
    directory = run_directory(args)
    if not math.isfinite(args.threshold) or not 0 < args.threshold <= 1:
        parser.error("--threshold must be in (0, 1]")
    if not math.isfinite(args.cosine_tolerance) or not 0 <= args.cosine_tolerance <= 2:
        parser.error("--cosine-tolerance must be in [0, 2]")
    write_report(
        directory,
        seed=args.seed,
        threshold=args.threshold,
        cosine_tolerance=args.cosine_tolerance,
    )


if __name__ == "__main__":
    main()
