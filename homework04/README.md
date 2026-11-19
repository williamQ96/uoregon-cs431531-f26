# Homework 4 — CUDA SpMV

This directory builds and runs on its own. It uses the official F26 starter and its original **cant** matrix, vector and answer (upstream 64ca246). The supplied prompt is in READ.ME.

```bash
# Set GPU_ARCH for the installed GPU and put its toolkit's nvcc on PATH.
make GPU_ARCH=sm_120
./spmv cant/cant.mtx cant/b.mtx myans.mtx 128 0
python3 benchmark.py --output results/wsl
```

The optional arguments are threads per block and a cap on grid blocks. A cap of zero sizes the grid to the row count. Each invocation runs CSR scalar, CSR warp and ELL, validates all three against the CPU COO reference, and writes the ELL output. The benchmark also checks that output against the supplied answer and records the actual grid and launched thread count for every configuration.

main.cc builds slot-major ELL on the CPU. spmv.cu contains the GPU allocation routines, pinned CopyData transfers, and the kernels. ELL allocation takes the original input-vector length and the padded width as distinct arguments. The CUDA build has no dependency on CUDA Samples headers. Use a toolkit that supports your GPU architecture. The provided spmv.srun is available for Talapas and expects an available CUDA_MODULE and an appropriate GPU_ARCH.

The committed results are from a real RTX 5090 under WSL2 using CUDA 13.2. The raw kernel timing batches, pinned transfer measurements, launch settings and verification records are in results/wsl. The same three independent test cases as in Homework 3 passed, including the rectangular no-nonzeros case. The report does not compare GPU transfer and kernel throughput as if they measured the same operation.

```bash
python3 -m pip install matplotlib
python3 analyze.py results/wsl
cd report
latexmk -pdf main.tex
```

The report uses the ACM acmart class. Open report/main.pdf for findings. The starter and Sections 3.2–3.3 of Bell and Garland's paper informed the implementation. AI assistance was used.
