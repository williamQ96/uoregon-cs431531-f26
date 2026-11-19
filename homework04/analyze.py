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


def scientific_tex(value):
    mantissa, exponent = f"{value:.2e}".split("e")
    return rf"\({float(mantissa):g}\times10^{{{int(exponent)}}}\)" if value else r"\(0\)"


def build_gpu(records, ax):
    methods = (
        ("csr_scalar", "CSR scalar", "#a65027", "o"),
        ("csr_warp", "CSR warp", "#146b75", "s"),
        ("ell", "ELL", "#59498e", "^"),
    )
    groups = defaultdict(list)
    for row in records:
        key = (row["method"], int(row["threads_per_block"]), int(row["block_cap"]), int(row["blocks"]))
        groups[key].append(float(row["seconds"]) * 1000)
    summary = []
    table = []
    wins = {}
    for method, label, color, marker in methods:
        rows = []
        for (name, threads, cap, blocks), values in sorted(groups.items()):
            if name == method:
                q1, _, q3 = statistics.quantiles(values, method="inclusive")
                rows.append(dict(method=method, threads_per_block=threads, block_cap=cap,
                                 blocks=blocks, launched_threads=threads * blocks,
                                 median_ms=statistics.median(values), q1_ms=q1, q3_ms=q3))
        summary.extend(rows)
        best = min(rows, key=lambda row: row["median_ms"])
        wins[method] = best
        auto = [row for row in rows if row["block_cap"] == 0]
        x = [row["threads_per_block"] for row in auto]
        ax.plot(x, [row["median_ms"] * 1000 for row in auto], marker=marker, color=color, label=label)
        ax.fill_between(x, [row["q1_ms"] * 1000 for row in auto], [row["q3_ms"] * 1000 for row in auto],
                        color=color, alpha=.13)
        cap_label = str(best["block_cap"]) if best["block_cap"] else "auto"
        table.append(f"{label} & {best['threads_per_block']} & {cap_label} & "
                     f"{best['blocks']:,} & {best['median_ms'] * 1000:.2f} \\\\")
    ticks = sorted({key[1] for key in groups})
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, labels=ticks)
    ax.set_xlabel("Threads per block (uncapped grid)")
    ax.set_ylabel("Time per SpMV (µs)")
    by_config = {(row["method"], row["threads_per_block"], row["block_cap"]): row
                 for row in summary}
    warp = wins["csr_warp"]
    scalar = wins["csr_scalar"]
    ell = wins["ell"]
    macros = {
        "WarpUs": f"{warp['median_ms'] * 1000:.2f}",
        "ScalarUs": f"{scalar['median_ms'] * 1000:.2f}",
        "EllUs": f"{ell['median_ms'] * 1000:.2f}",
        "EllRatio": f"{ell['median_ms'] / warp['median_ms']:.2f}",
        "WarpCapUs": f"{by_config['csr_warp', 64, 320]['median_ms'] * 1000:.2f}",
        "WarpAutoUs": f"{by_config['csr_warp', 64, 0]['median_ms'] * 1000:.2f}",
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
    summary, macros = build_gpu(records, ax)
    transfers = load(args.dataset / "transfers.csv")
    for name, buffer in (("CsrCopy", "csr_values"), ("EllCopy", "ell_values")):
        rate = statistics.median(float(row["gb_per_second"]) for row in transfers
                                 if row["buffer"] == buffer)
        macros[name] = f"{rate:.1f}"
    internal = max(float(row[method]) for row in verification
                   for method in ("csr_scalar", "csr_warp", "ell"))
    macros["OfficialError"] = scientific_tex(max(float(row["max_error_vs_official"]) for row in verification))
    macros["InternalError"] = scientific_tex(internal)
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
