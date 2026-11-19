#!/usr/bin/env python3
import argparse
import csv
import hashlib
import math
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
    parser = argparse.ArgumentParser(description="Measure CUDA CSR and ELL on cant")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    reference = read_vector(ROOT / "cant/ans.mtx")
    records = []
    transfers = []
    validation = []
    methods = ("csr_scalar", "csr_warp", "ell")
    with tempfile.TemporaryDirectory() as tmp:
        answer = Path(tmp) / "answer.mtx"
        for threads in (32, 64, 128, 256, 512):
            for cap in (0, 320, 1024):
                run = subprocess.run(["./spmv", "cant/cant.mtx", "cant/b.mtx",
                                      str(answer), str(threads), str(cap)],
                                     cwd=ROOT, text=True, capture_output=True, check=True)
                lines = [line.split(",") for line in run.stdout.splitlines()]
                matrix = next(fields[1:] for fields in lines if fields[0] == "matrix")
                device = next(fields[1:] for fields in lines if fields[0] == "gpu")
                error = verify_output(answer, reference)
                seen = set()
                verified = {}
                copy_index = 0
                for kind, *fields in lines:
                    if kind == "sample":
                        method, p, grid_cap, blocks, sample, seconds = fields
                        key = method, int(sample)
                        if (int(p) != threads or int(grid_cap) != cap or key in seen
                                or not math.isfinite(float(seconds)) or float(seconds) <= 0):
                            raise ValueError("Invalid CUDA timing record")
                        seen.add(key)
                        records.append(dict(method=method, threads_per_block=threads, block_cap=cap,
                                            blocks=int(blocks), launched_threads=threads * int(blocks),
                                            sample=int(sample), seconds=float(seconds)))
                    elif kind == "copy_h2d":
                        name = ("csr_row_ptr", "csr_columns", "csr_values", "csr_x",
                                "ell_columns", "ell_values", "ell_x")[copy_index]
                        transfers.append(dict(threads_per_block=threads, block_cap=cap, buffer=name,
                                              bytes=int(fields[0]), milliseconds=float(fields[1]),
                                              gb_per_second=float(fields[2])))
                        copy_index += 1
                    elif kind == "verified":
                        verified[fields[0]] = float(fields[1])
                if seen != {(method, i) for method in methods for i in range(7)}:
                    raise ValueError("Incomplete CUDA sampling")
                if set(verified) != set(methods) or copy_index != 7:
                    raise ValueError("Missing verification or transfer record")
                validation.append(dict(threads_per_block=threads, block_cap=cap,
                                       max_error_vs_official=error, **verified))
                print(f"{threads} threads per block, cap {cap}: max official error {error:.3g}", flush=True)
                if threads == 128 and cap == 0:
                    (output / "cant-result.mtx").write_bytes(answer.read_bytes())
    write_csv(output / "raw.csv", records)
    write_csv(output / "transfers.csv", transfers)
    write_csv(output / "verification.csv", validation)
    (output / "environment.txt").write_text(
        f"matrix,rows,cols,expanded_nnz,ell_width\ncant,{','.join(matrix)}\n"
        f"CUDA GPU,SM count,compute capability\n{','.join(device)}\n"
        f"7 batches of 100 launches per kernel after 10 warmup launches.\n"
        f"Matrix SHA-256: {hashlib.sha256((ROOT / 'cant/cant.mtx').read_bytes()).hexdigest()}\n"
        + capture(["uname", "-sr"]) + "\n" + capture(["nvcc", "--version"]) + "\n"
        + capture(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"]) + "\n"
    )


if __name__ == "__main__":
    main()
