#!/usr/bin/env python3
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent

def read_vector(path):
    fields = path.read_text().split()
    values = list(map(float, fields[1:]))
    if not fields or int(fields[0]) != len(values) or not all(map(math.isfinite, values)):
        raise ValueError(f"Invalid vector: {path}")
    return values


def verify_output(path, reference):
    values = read_vector(path)
    if len(values) != len(reference):
        raise ValueError("Output and reference lengths differ")
    error = max((abs(a - b) for a, b in zip(values, reference)), default=0.0)
    if error > 1e-6:
        raise ValueError(f"Official answer mismatch: max absolute error {error:g}")
    return error


def write_csv(path, records):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def capture(args):
    return subprocess.check_output(args, text=True).strip()

def main():
    parser = argparse.ArgumentParser(description="Measure the four CPU SpMV methods on cant")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    reference = read_vector(ROOT / "cant/ans.mtx")
    threads_to_test = [p for p in (1, 2, 4, 8, 16, 32) if p <= len(os.sched_getaffinity(0))]
    records = []
    validation = []
    with tempfile.TemporaryDirectory() as tmp:
        answer = Path(tmp) / "answer.mtx"
        for p in threads_to_test:
            env = os.environ.copy()
            env.update(OMP_NUM_THREADS=str(p), OMP_PLACES="cores", OMP_PROC_BIND="close")
            run = subprocess.run(["./spmv", "cant/cant.mtx", "cant/b.mtx", str(answer), "7"],
                                 cwd=ROOT, env=env, text=True, capture_output=True, check=True)
            error = verify_output(answer, reference)
            diff = subprocess.run(["diff", "-q", str(answer), "cant/ans.mtx"],
                                  cwd=ROOT, capture_output=True, text=True)
            if diff.returncode not in (0, 1):
                raise RuntimeError(diff.stderr)
            lines = [line.split(",") for line in run.stdout.splitlines()]
            matrix = next(values[1:] for values in lines if values[0] == "matrix")
            conversion = next(float(values[1]) for values in lines if values[0] == "conversion_seconds")
            seen = set()
            for kind, *values in lines:
                if kind != "sample":
                    continue
                method, thread, sample, seconds, error_vs_serial = values
                key = method, int(sample)
                if int(thread) != p or key in seen or not math.isfinite(float(seconds)) or float(seconds) <= 0:
                    raise ValueError("Invalid CPU timing record")
                seen.add(key)
                records.append(dict(method=method, threads=p, sample=int(sample),
                                    seconds=float(seconds), max_error_vs_serial=float(error_vs_serial)))
            expected = {(method, i) for method in ("coo_serial", "csr_serial", "coo_openmp", "csr_openmp")
                        for i in range(7)}
            if seen != expected:
                raise ValueError("Incomplete CPU sampling")
            validation.append(dict(threads=p, max_error_vs_official=error,
                                   diff_status=diff.returncode, conversion_seconds=conversion))
            print(f"{p} threads: verified official answer, max error {error:.3g}", flush=True)
            if p == threads_to_test[-1]:
                (output / "cant-result.mtx").write_bytes(answer.read_bytes())
    write_csv(output / "raw.csv", records)
    write_csv(output / "verification.csv", validation)
    (output / "environment.txt").write_text(
        f"matrix,rows,cols,expanded_nnz\ncant,{','.join(matrix)}\n"
        f"OpenMP places=cores, binding=close. 7 samples of 10 calls per method.\n"
        f"Matrix SHA-256: {hashlib.sha256((ROOT / 'cant/cant.mtx').read_bytes()).hexdigest()}\n"
        + capture(["uname", "-sr"]) + "\n" + capture(["gcc", "--version"]) + "\n"
        + capture(["lscpu"]) + "\n"
    )


if __name__ == "__main__":
    main()
