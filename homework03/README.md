# Homework 3 — OpenMP SpMV

This directory builds and runs on its own. It uses the official F26 starter and its original **cant** matrix, vector and answer (upstream 64ca246). The supplied prompt is in READ.ME.

```bash
make
OMP_NUM_THREADS=8 ./spmv cant/cant.mtx cant/b.mtx myans.mtx
python3 benchmark.py --output results/wsl
```

The five required functions are in main.c. Conversion uses per-thread row histograms, a blocked prefix sum over row counts, and stable parallel scatter. COO uses per-row locks and CSR owns output rows. The coordinate reader converts indices to zero-based and expands symmetry before conversion. Both serial versions run in the same executable and serve as baselines.

The committed results come from WSL2 on the Ryzen 9 9950X3D with GCC 15.2.0. Timings, environment, and correctness are in results/wsl. Plain diff reports a difference for the supplied answer's line endings, while the normalized CSR vector and the supplied answer match exactly. The documented numeric tolerance is 1e-6. Three additional test cases exercise unsorted duplicate entries with an empty row, an all-zero rectangular matrix, and symmetric expansion.

```bash
python3 -m pip install matplotlib
python3 analyze.py results/wsl
cd report
latexmk -pdf main.tex
```

The report uses the ACM acmart class. Open report/main.pdf for the results. The starter and Section 3 of Bell and Garland's paper informed the implementation. AI assistance was used.
