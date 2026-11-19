#!/usr/bin/env python3
"""Summarize recorded timing batches and generate the LaTeX table and figure."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def load(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def write_summary(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_cpu(records, ax):
    methods = (
        ("coo_serial", "COO serial", "#a65027", "--", None),
        ("csr_serial", "CSR serial", "#285482", "--", None),
        ("coo_openmp", "COO OpenMP", "#a65027", "-", "s"),
        ("csr_openmp", "CSR OpenMP", "#285482", "-", "o"),
    )
    groups = defaultdict(list)
    for row in records:
        groups[row["method"], int(row["threads"])].append(float(row["seconds"]) * 1000)
    summary = []
    table = []
    best_by_method = {}
    for method, label, color, linestyle, marker in methods:
        rows = []
        for (name, threads), values in sorted(groups.items()):
            if name == method:
                q1, _, q3 = statistics.quantiles(values, method="inclusive")
                rows.append(dict(method=method, threads=threads, median_ms=statistics.median(values),
                                 q1_ms=q1, q3_ms=q3))
        best = min(rows, key=lambda row: row["median_ms"])
        pooled = statistics.median(value for (name, _), values in groups.items()
                                   if name == method for value in values)
        best_by_method[method] = best, pooled
        summary.extend(rows)
        if method.endswith("_serial"):
            ax.axhline(pooled, label=label, color=color, linestyle=linestyle)
            table.append(f"{label} & -- & {pooled:.3f} \\\\")
        else:
            x = [row["threads"] for row in rows]
            ax.plot(x, [row["median_ms"] for row in rows], marker=marker, color=color, label=label)
            ax.fill_between(x, [row["q1_ms"] for row in rows],
                            [row["q3_ms"] for row in rows], color=color, alpha=.13)
            table.append(f"{label} & {best['threads']} & {best['median_ms']:.3f} \\\\")
    ticks = sorted({key[1] for key in groups})
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, labels=ticks)
    ax.set_xlabel("OpenMP threads")
    ax.set_ylabel("Time per SpMV (ms)")
    ax.set_yscale("log")
    coo = best_by_method["coo_openmp"][0]
    csr = best_by_method["csr_openmp"][0]
    coo_ratio = best_by_method["coo_serial"][1] / coo["median_ms"]
    csr_ratio = best_by_method["csr_serial"][1] / csr["median_ms"]
    macros = {
        "BestCooP": coo["threads"], "BestCsrP": csr["threads"],
        "CooSpeedup": f"{coo_ratio:.2f}", "CsrSpeedup": f"{csr_ratio:.2f}",
        "CooVsCsr": f"{coo['median_ms'] / csr['median_ms']:.1f}",
        "ThreadList": ", ".join(map(str, ticks)),
        "ResultRows": "\n".join(table),
    }
    return summary, macros


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", type=Path, default=ROOT / "results/wsl")
    args = parser.parse_args()
    records = load(args.dataset / "raw.csv")
    verification = load(args.dataset / "verification.csv")
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.35, 2.10), layout="constrained")
    summary, macros = build_cpu(records, ax)
    internal = max(float(row["max_error_vs_serial"]) for row in records)
    macros["OfficialError"] = f"{max(float(row['max_error_vs_official']) for row in verification):.3g}"
    mantissa, exponent = f"{internal:.2e}".split("e")
    macros["InternalError"] = rf"\({float(mantissa):g}\times10^{{{int(exponent)}}}\)" if internal else r"\(0\)"
    macros["SampleCount"] = len(records)
    ax.grid(axis="y", alpha=.18, which="both")
    ax.legend(frameon=False, fontsize=6.6)
    report = ROOT / "report"
    write_summary(args.dataset / "summary.csv", summary)
    fig.savefig(report / "scaling.pdf")
    with (report / "metrics.tex").open("w", encoding="ascii") as file:
        for name, value in macros.items():
            file.write(f"\\newcommand{{\\{name}}}{{{value}}}\n")
    print(f"{len(records)} timings across {len(summary)} configurations")


if __name__ == "__main__":
    main()
