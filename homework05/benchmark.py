#!/usr/bin/env python3
"""Run and validate the starter executable within a Slurm allocation."""
import argparse
import csv
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import random
import subprocess

ROOT = Path(__file__).resolve().parent
TIMERS = ("broadcast_s", "scatter_s", "locks_s", "multiply_s", "reduce_s", "distributed_s")


@dataclass(frozen=True)
class Layout:
    nodes: int
    ranks: int
    threads: int

    @property
    def label(self):
        return f"{self.nodes}n-{self.ranks}r-{self.threads}t"


def capture(command, **kwargs):
    return subprocess.check_output(command, text=True, **kwargs).strip()


def read_vector(path):
    fields = path.read_text().split()
    values = [float(v) for v in fields[1:]]
    if not fields or int(fields[0]) != len(values) or not all(map(math.isfinite, values)):
        raise ValueError(f"Invalid vector in {path}")
    return values


def error_against(path, expected):
    values = read_vector(path)
    if len(values) != len(expected):
        raise ValueError("Result length differs from reference")
    error = max((abs(a - b) for a, b in zip(values, expected)), default=0.0)
    if error > 1e-6:
        raise ValueError(f"Max absolute error {error:g} exceeds 1e-6")
    return error


def execute(layout, hosts, binary, matrix, vector, answer, log, binding=False):
    if hosts:
        cpu_bind = "verbose,cores" if binding else "cores"
        options = [
            "srun", "--mpi=pmix", "--exact", "--kill-on-bad-exit=1",
            "--nodes", str(layout.nodes), "--nodelist", ",".join(hosts[:layout.nodes]),
            "--ntasks", str(layout.ranks),
            "--ntasks-per-node", str(layout.ranks // layout.nodes),
            "--cpus-per-task", str(layout.threads), "--cpu-bind", cpu_bind,
        ]
    else:
        options = ["mpirun", "-np", str(layout.ranks), "--bind-to", "core",
                   "--map-by", f"slot:PE={layout.threads}", "-x", "OMP_NUM_THREADS",
                   "-x", "OMP_DYNAMIC", "-x", "OMP_PLACES", "-x", "OMP_PROC_BIND"]
        if binding:
            options.append("--report-bindings")
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS=str(layout.threads), OMP_DYNAMIC="false",
               OMP_PLACES="cores", OMP_PROC_BIND="close")
    cmd = [*options, str(binary), str(matrix), str(vector), str(answer)]
    run = subprocess.run(cmd, cwd=ROOT, env=env, text=True, capture_output=True, timeout=90)
    log.write("$ " + " ".join(cmd) + "\n" + run.stdout + run.stderr + "\n")
    log.flush()
    run.check_returncode()
    records = [line.split(",")[1:] for line in run.stdout.splitlines()
               if line.startswith("mpi_sample,")]
    if len(records) != 1:
        raise ValueError("Expected one rank-zero timing record")
    ranks, min_threads, max_threads, m, n, nnz = map(int, records[0][:6])
    if (ranks, min_threads, max_threads) != (layout.ranks, layout.threads, layout.threads):
        raise ValueError(f"Actual MPI/OpenMP layout differs from {layout.label}")
    values = dict(zip(TIMERS, map(float, records[0][6:])))
    if (len(values) != len(TIMERS) or not all(math.isfinite(v) and v >= 0 for v in values.values())
            or values["distributed_s"] <= 0):
        raise ValueError("Invalid timing record")
    return dict(rows=m, columns=n, nonzeros=nnz, **values)


def verify_edges(output, hosts, binary, log):
    inputs = output / "checks"
    inputs.mkdir(exist_ok=True)
    matrix = inputs / "a.mtx"
    vector = inputs / "x.mtx"
    answer = inputs / "answer.mtx"
    vector.write_text("6\n1\n2\n3\n4\n5\n6\n")
    matrix.write_text("%%MatrixMarket matrix coordinate real general\n4 6 5\n"
                      "3 6 2\n1 4 2\n4 3 -1\n1 4 -1\n3 2 3\n")
    execute(Layout(1, 4, 2), hosts, binary, matrix, vector, answer, log, binding=True)
    error_against(answer, [4, 0, 18, -3])
    execute(Layout(1, 8, 1), hosts, binary, matrix, vector, answer, log)
    error_against(answer, [4, 0, 18, -3])
    matrix.write_text("%%MatrixMarket matrix coordinate real general\n4 6 0\n")
    execute(Layout(1, 4, 1), hosts, binary, matrix, vector, answer, log)
    error_against(answer, [0, 0, 0, 0])
    (output / "edge-checks.txt").write_text(
        "PASS: 4 ranks split 5 entries (remainder), 8 ranks split 5 entries (empty ranks), "
        "and 4 ranks split a zero-entry rectangular matrix. The first two inputs also "
        "contain duplicate coordinates and an empty output row.\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("single", "multinode"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--binary", type=Path, default=ROOT / "spmv")
    parser.add_argument("--local", action="store_true", help="Local single-node validation")
    args = parser.parse_args()
    if args.samples < 1 or (args.local and args.mode != "single"):
        parser.error("Use at least one sample. Local mode supports single-node only")
    if not args.local and not os.environ.get("SLURM_JOB_ID"):
        parser.error("Run on a Slurm compute allocation or explicitly select --local")

    hosts = []
    if not args.local:
        hosts = capture(["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]]).splitlines()
    output = args.output.resolve()
    binary = args.binary.resolve(strict=True)
    output.mkdir(parents=True, exist_ok=False)
    matrix, vector, reference = [ROOT / "cant" / path for path in ("cant.mtx", "b.mtx", "ans.mtx")]
    expected = read_vector(reference)
    answer = output / "cant-result.mtx"

    if args.mode == "single":
        layouts = [Layout(1, p, 1) for p in (1, 2, 4, 8)]
        layouts.extend(Layout(1, 1, t) for t in ((4, 8) if args.local else (4, 8, 28)))
    else:
        if len(hosts) < 2:
            parser.error("Multinode mode needs at least two allocated nodes")
        layouts = [Layout(nodes, nodes, threads)
                   for nodes in (1, 2, 4) if nodes <= len(hosts)
                   for threads in (1, 28)]

    with (output / "environment.txt").open("w") as info:
        print(f"platform={('local' if args.local else 'Talapas')}", file=info)
        print(f"job_id={os.environ.get('SLURM_JOB_ID', '')}", file=info)
        print(f"hosts={','.join(hosts)}", file=info)
        print(f"git_source={os.environ.get('HW05_SOURCE_REV', 'see source hashes')}", file=info)
        if hosts:
            print("MPI launcher: srun --mpi=pmix --exact", file=info)
            print(capture(["scontrol", "show", "job", os.environ["SLURM_JOB_ID"]]), file=info)
        print(capture(["ompi_info", "--version"]), file=info)
        print(capture(["mpic++", "--showme:command"]), file=info)
        print(capture(["mpic++", "--version"]), file=info)
        print(capture(["lscpu"]), file=info)
        print("OMP_DYNAMIC=false, OMP_PLACES=cores, OMP_PROC_BIND=close", file=info)
        for path in (matrix, vector, reference, ROOT / "main.cc", binary):
            with path.open("rb") as stream:
                print(f"sha256 {path.name} {hashlib.file_digest(stream, 'sha256').hexdigest()}", file=info)

    with (output / "runs.log").open("w") as log, (output / "raw.csv").open("w", newline="") as raw:
        writer = csv.DictWriter(raw, fieldnames=[
            "job_id", "nodes", "ranks", "threads", "sample", "rows", "columns",
            "nonzeros", *TIMERS, "max_abs_error",
        ])
        writer.writeheader()
        if args.mode == "single":
            verify_edges(output, hosts, binary, log)
        for layout in layouts:
            execute(layout, hosts, binary, matrix, vector, answer, log, binding=True)
            error_against(answer, expected)
        rng = random.Random(43153105)
        for sample in range(args.samples):
            order = layouts.copy()
            rng.shuffle(order)
            for layout in order:
                record = execute(layout, hosts, binary, matrix, vector, answer, log)
                error = error_against(answer, expected)
                writer.writerow(dict(job_id=os.environ.get("SLURM_JOB_ID", ""), nodes=layout.nodes,
                                     ranks=layout.ranks, threads=layout.threads, sample=sample,
                                     **record, max_abs_error=error))
                raw.flush()
            print(f"Completed sample {sample + 1}/{args.samples} across {len(layouts)} layouts", flush=True)


if __name__ == "__main__":
    main()
