# Homework 5 Â· Distributed COO SpMV

This directory is based on the F26 course starter, commit
[64ca246](https://github.com/UOCS431531/uoregon-cs431531-f26-assignments/tree/64ca246de3e07b5b3edef29908bc781c327bdd32/homework05).
The supplied `cant` data and `mpi_test.batch` are included.

`spmv_coo_naive` broadcasts the dimensions and input vector, distributes
balanced contiguous ranges with three `MPI_Scatterv` calls, runs the starter's
OpenMP COO multiplication, and reduces the dense partial vectors to rank zero.
The partition gives the first remainder ranks one extra entry. The local code
receives the exact local count, including ranks with zero entries. Rank zero
keeps the first input slice in place. The starter uses one-based indices
in its COO arrays. Its multiplication converts these when indexing vectors.

The starter's `main` initializes the rank-zero-only arguments for non-root
ranks to avoid passing indeterminate values, requests `MPI_THREAD_FUNNELED`,
and frees its output after writing. The Matrix Market reader, local COO
implementation, output format, and disabled 2-D example remain as supplied.

## Run

Use the course MPI module on Talapas. Use the compiler flags in the benchmark
script when reproducing the optimized timings. The unmodified starter
`make` also builds the program.

```bash
module load openmpi/4.1.5
make flags='-O3 -g -std=c++14 -Wall -Wextra -fopenmp -DDEBUG=0'
OMP_NUM_THREADS=1 srun --mpi=pmix --ntasks=4 --cpus-per-task=1 ./spmv cant/cant.mtx cant/b.mtx ans.mtx
```

Run the example inside a compute allocation. Talapas's Open MPI 4.1.5
module launches MPI tasks through Slurm's PMIx plugin. The benchmark uses
Slurm steps for each layout and builds one executable per allocation.
Submit from this directory. The single-node allocation reserves 28 CPU slots
for the MPI and OpenMP sweeps.

```bash
sbatch --parsable --constraint=7713 benchmark.batch single
sbatch --parsable --constraint=7713 --nodes=4 --ntasks-per-node=1 --cpus-per-task=28 benchmark.batch multinode
```

A two-node allocation also works with the multinode script. Its timed layouts
use one rank per node with one or 28 threads per rank. It selects subsets of
the allocated nodes using their Slurm hostnames and maps ranks to physical
cores. The benchmark checks the actual OpenMP team size on every rank.

`benchmark.py` uses one untimed launch per layout and randomizes layout order
within each of seven measured rounds. It compares each output with the
supplied answer using a maximum absolute error tolerance of `1e-6`.
Single-node validation also tests uneven partitions, empty ranks, duplicate
coordinates, empty rows and a matrix with zero entries.

The distributed timer is the maximum elapsed time over all ranks, after an
initial barrier, through the result reduction. It includes distribution,
local allocation, lock creation, and multiplication. It excludes matrix
loading, rank startup, result writing and the separate timing reduction.
Individual phase maxima can come from different ranks, so summing them does
not give the distributed elapsed time.

## Report

`analyze.py` accepts one or more measured result directories. It writes the
full summary, figure, and LaTeX inputs into `report/` by default. It needs
Python 3.10+ and Matplotlib. The ACM report requires the `acmart` class.

```bash
python3 analyze.py results/talapas-JOBID results/talapas-MULTINODE_JOBID
cd report
latexmk -pdf main.tex
```

The implementation, analysis, and report used AI assistance.

## Recorded verification

The [report](report/main.pdf) uses Talapas measurements from jobs 49121856
(single node) and 49121908 (four-node allocation). Both completed with exit
code `0:0`. The first job measured seven layouts (49 trials). The second
measured six layouts on 1, 2, and 4 active nodes (42 trials). The largest
absolute error against the supplied answer was about `1e-10`.

The `results/talapas-*` directories contain raw timings, application logs,
Slurm accounting, the execution environment, and result vectors. Accounting
confirms that the requested numbers of nodes, ranks, and cores were used
in each step. The `results/launch-49121775` directory preserves the initial
launcher failure. The cluster's Open MPI 4.1.5 installation disabled the
legacy `mpirun` command, so the successful experiments used `srun --mpi=pmix`.

To regenerate the cluster figures and tables:

```bash
python3 analyze.py results/talapas-49121856 results/talapas-49121908
```

The earlier WSL2 diagnostic data remains available in `results/local-wsl`.
To repeat the local measurements with Open MPI and preserve the Talapas
report files:

```bash
make flags='-O3 -g -std=c++14 -Wall -Wextra -fopenmp -DDEBUG=0'
python3 benchmark.py single --local --output results/local-new
python3 analyze.py results/local-new --output results/local-new/analysis
```
