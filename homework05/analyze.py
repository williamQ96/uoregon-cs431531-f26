#!/usr/bin/env python3
"""Summarize repeated MPI SpMV measurements and generate report assets."""
import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PHASES = ("broadcast_s", "scatter_s", "locks_s", "multiply_s", "reduce_s", "distributed_s")


def read_runs(datasets):
    groups = defaultdict(list)
    for dataset in datasets:
        path = dataset / "raw.csv"
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                layout = tuple(int(row[k]) for k in ("nodes", "ranks", "threads"))
                groups[dataset.name, *layout].append(row)
    if not groups:
        raise ValueError("No measurements")
    return groups


def summarize(groups):
    summary = []
    for (dataset, nodes, ranks, threads), runs in sorted(groups.items()):
        ids = [int(r["sample"]) for r in runs]
        if sorted(ids) != list(range(len(ids))) or len(ids) < 3:
            raise ValueError("Each configuration must have at least three unique samples")
        medians = {}
        for name in PHASES:
            values = [float(r[name]) * 1000 for r in runs]
            if not all(math.isfinite(v) and v >= 0 for v in values):
                raise ValueError("Invalid phase time")
            medians[name.removesuffix("_s") + "_ms"] = statistics.median(values)
        quartiles = statistics.quantiles([float(r["distributed_s"]) * 1000 for r in runs],
                                        method="inclusive")
        summary.append(dict(dataset=dataset, job_id=runs[0]["job_id"], nodes=nodes, ranks=ranks,
                            threads=threads, samples=len(runs), **medians,
                            q1_ms=quartiles[0], q3_ms=quartiles[2],
                            max_abs_error=max(float(r["max_abs_error"]) for r in runs)))
    baselines = {row["dataset"]: row for row in summary
                 if (row["nodes"], row["ranks"], row["threads"]) == (1, 1, 1)}
    for row in summary:
        baseline = baselines[row["dataset"]]
        row["distributed_speedup"] = baseline["distributed_ms"] / row["distributed_ms"]
        row["multiply_speedup"] = baseline["multiply_ms"] / row["multiply_ms"]
    return summary


def plot(summary, output):
    datasets = sorted({row["dataset"] for row in summary})
    fig, axes = plt.subplots(len(datasets), 1, figsize=(3.35, 2.12 * len(datasets)),
                             layout="constrained", squeeze=False, sharey=True)
    for dataset, axis_row in zip(datasets, axes):
        ax = axis_row[0]
        rows = [row for row in summary if row["dataset"] == dataset]
        labels = [f"{r['nodes']}/{r['ranks']}/{r['threads']}" for r in rows]
        points = list(range(len(rows)))
        for field, label, color, marker in (
            ("distributed_ms", "Distributed call", "#305e87", "o"),
            ("multiply_ms", "Local COO", "#ad562b", "s"),
        ):
            ax.plot(points, [r[field] for r in rows], color=color, marker=marker,
                    linewidth=1.1, markersize=3.8, label=label)
        ax.fill_between(points, [r["q1_ms"] for r in rows], [r["q3_ms"] for r in rows],
                        color="#305e87", alpha=0.17)
        ax.set_xticks(points, labels, rotation=26)
        title = "Multinode allocation" if any(r["nodes"] > 1 for r in rows) else "Single node"
        ax.set_title(f"{title} · Job {rows[0]['job_id']}" if rows[0]["job_id"] else "Local WSL2")
        ax.set_ylabel("Median time (ms)")
        ax.grid(axis="y", alpha=0.25)
    ymax = max(max(row["q3_ms"], row["distributed_ms"], row["multiply_ms"]) for row in summary)
    axes[0][0].set_ylim(0, ymax * 1.06)
    axes[-1][0].set_xlabel("Nodes / ranks / threads per rank")
    axes[0][0].legend(frameon=False, fontsize=7)
    fig.savefig(output / "scaling.pdf")
    plt.close(fig)


def write_report_inputs(summary, output):
    lines = ["\\begin{tabular}{rrrrrr}", "\\toprule",
             r"Nodes & Ranks & Threads & Scatter & Compute & Total \\",
             "\\midrule"]
    last = None
    for r in summary:
        if r["dataset"] != last:
            if last is not None:
                lines.append(r"\midrule")
            title = f"Slurm job {r['job_id']}" if r["job_id"] else "Local WSL2"
            lines.append(r"\multicolumn{6}{l}{" + title + r"} \\")
            last = r["dataset"]
        lines.append(
            f"{r['nodes']} & {r['ranks']} & {r['threads']} & {r['scatter_ms']:.2f} & "
            + f"{r['multiply_ms']:.2f} & {r['distributed_ms']:.2f} " + r"\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    (output / "table.tex").write_text("\n".join(lines) + "\n", encoding="ascii")
    error = max(r["max_abs_error"] for r in summary)
    mantissa, exponent = f"{error:.2e}".split("e")
    error_tex = rf"\({float(mantissa):g}\times 10^{{{int(exponent)}}}\)" if error else r"\(0\)"
    macros = {
        "SampleCount": sum(r["samples"] for r in summary),
        "LayoutCount": len(summary),
        "MaxError": error_tex,
    }
    (output / "metrics.tex").write_text(
        "".join(r"\newcommand{\%s}{%s}" % (k, v) + "\n" for k, v in macros.items()),
        encoding="ascii",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "report")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    summary = summarize(read_runs(args.datasets))
    with (args.output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    plot(summary, args.output)
    write_report_inputs(summary, args.output)
    fields = ("job_id", "nodes", "ranks", "threads", "multiply_ms", "scatter_ms", "distributed_ms")
    for r in summary:
        print(" ".join(str(r[k]) for k in fields))


if __name__ == "__main__":
    main()
