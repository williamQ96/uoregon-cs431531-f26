#include "main.h"
#include "matrix_io.h"

#include <string.h>

void convert_coo_to_csr(int *row_ind, int *col_ind, double *val, int m, int n,
                        int nnz, unsigned int **csr_row_ptr,
                        unsigned int **csr_col_ind, double **csr_vals)
{
    (void)n;
    unsigned int *row_ptr = allocate_array((size_t)m + 1, sizeof(*row_ptr));
    unsigned int *col = allocate_array((size_t)nnz, sizeof(*col));
    double *values = allocate_array((size_t)nnz, sizeof(*values));
    int workers = omp_get_max_threads();
    size_t pitch = ((size_t)m + 15) / 16 * 16 + 16;
    unsigned int *counts = allocate_array(pitch, (size_t)workers * sizeof(*counts));
    unsigned int *block_totals = allocate_array((size_t)workers, sizeof(*block_totals));
    row_ptr[0] = 0;

    #pragma omp parallel default(none) shared(row_ind, col_ind, val, m, nnz, row_ptr, col, values, counts, block_totals, pitch)
    {
        int thread = omp_get_thread_num();
        int team = omp_get_num_threads();
        size_t first = (size_t)nnz * thread / team;
        size_t last = (size_t)nnz * (thread + 1) / team;
        int first_row = (size_t)m * thread / team;
        int last_row = (size_t)m * (thread + 1) / team;
        unsigned int *local = counts + pitch * thread;

        /* Each worker counts a contiguous input slice in its own histogram. */
        memset(local, 0, pitch * sizeof(*local));
        for (size_t k = first; k < last; ++k) ++local[row_ind[k]];
        #pragma omp barrier

        /* Combine histograms and compute inclusive offsets within row blocks. */
        unsigned int sum = 0;
        for (int row = first_row; row < last_row; ++row) {
            for (int t = 0; t < team; ++t) sum += counts[pitch * t + row];
            row_ptr[row + 1] = sum;
        }
        block_totals[thread] = sum;
        #pragma omp barrier
        #pragma omp single
        {
            unsigned int offset = 0;
            for (int t = 0; t < team; ++t) {
                unsigned int length = block_totals[t];
                block_totals[t] = offset;
                offset += length;
            }
        }
        for (int row = first_row; row < last_row; ++row)
            row_ptr[row + 1] += block_totals[thread];
        #pragma omp barrier

        /* Turn counts into disjoint per-thread write ranges, in input order. */
        for (int row = first_row; row < last_row; ++row) {
            unsigned int offset = row_ptr[row];
            for (int t = 0; t < team; ++t) {
                unsigned int *cursor = &counts[pitch * t + row];
                unsigned int length = *cursor;
                *cursor = offset;
                offset += length;
            }
        }
        #pragma omp barrier
        for (size_t k = first; k < last; ++k) {
            unsigned int j = local[row_ind[k]]++;
            col[j] = col_ind[k];
            values[j] = val[k];
        }
    }
    free(counts);
    free(block_totals);
    *csr_row_ptr = row_ptr;
    *csr_col_ind = col;
    *csr_vals = values;
}

void spmv_coo(int *row, int *col, double *val, int m, int n, int nnz,
              double *x, double *y, omp_lock_t *locks)
{
    (void)n;
    #pragma omp parallel default(none) shared(row, col, val, m, nnz, x, y, locks)
    {
        #pragma omp for schedule(static)
        for (int r = 0; r < m; ++r) y[r] = 0.0;
        #pragma omp for schedule(static)
        for (int k = 0; k < nnz; ++k) {
            int r = row[k];
            double term = val[k] * x[col[k]];
            omp_set_lock(&locks[r]);
            y[r] += term;
            omp_unset_lock(&locks[r]);
        }
    }
}

static inline double row_product(const unsigned int *row_ptr, const unsigned int *col,
                                 const double *val, const double *x, int row)
{
    double sum = 0.0;
    for (unsigned int k = row_ptr[row]; k < row_ptr[row + 1]; ++k)
        sum += val[k] * x[col[k]];
    return sum;
}

void spmv(unsigned int *row_ptr, unsigned int *col, double *val, int m, int n,
          int nnz, double *x, double *y)
{
    (void)n;
    (void)nnz;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < m; ++r) y[r] = row_product(row_ptr, col, val, x, r);
}

void spmv_coo_ser(int *row, int *col, double *val, int m, int n, int nnz,
                  double *x, double *y)
{
    (void)n;
    memset(y, 0, (size_t)m * sizeof(*y));
    for (int k = 0; k < nnz; ++k) y[row[k]] += val[k] * x[col[k]];
}

void spmv_ser(unsigned int *row_ptr, unsigned int *col, double *val, int m, int n,
              int nnz, double *x, double *y)
{
    (void)n;
    (void)nnz;
    for (int r = 0; r < m; ++r) y[r] = row_product(row_ptr, col, val, x, r);
}

int main(int argc, char **argv)
{
    if (argc != 4 && argc != 5) {
        fprintf(stderr, "Usage: %s <matrix> <vector> <result> [samples]\n", argv[0]);
        return EXIT_FAILURE;
    }
    int samples = 1;
    if (argc == 5) {
        char *end;
        long count = strtol(argv[4], &end, 10);
        if (end == argv[4] || *end || count < 1 || count > 100)
            fail("Samples must be between 1 and 100");
        samples = (int)count;
    }
    omp_set_dynamic(0);
    CooMatrix a = read_matrix(argv[1]);
    double *x = read_vector(argv[2], a.cols);
    unsigned int *row_ptr, *col;
    double *values;
    double start = omp_get_wtime();
    convert_coo_to_csr(a.row, a.col, a.value, a.rows, a.cols, a.nnz, &row_ptr, &col, &values);
    double conversion = omp_get_wtime() - start;
    omp_lock_t *locks = allocate_array((size_t)a.rows, sizeof(*locks));
    for (int r = 0; r < a.rows; ++r) omp_init_lock(&locks[r]);
    double *reference = allocate_array((size_t)a.rows, sizeof(*reference));
    double *result = allocate_array((size_t)a.rows, sizeof(*result));
    spmv_coo_ser(a.row, a.col, a.value, a.rows, a.cols, a.nnz, x, reference);
    const char *names[] = {"coo_serial", "csr_serial", "coo_openmp", "csr_openmp"};
    enum { iterations = 10 };

    printf("matrix,%d,%d,%d\n", a.rows, a.cols, a.nnz);
    printf("conversion_seconds,%.12g\n", conversion);
    /* Warm every path, then rotate the timing order across samples. */
    for (int sample = -1; sample < samples; ++sample) {
        for (int i = 0; i < 4; ++i) {
            int method = (i + sample + 1) % 4;
            int reps = sample < 0 ? 1 : iterations;
            start = omp_get_wtime();
            for (int rep = 0; rep < reps; ++rep) {
                switch (method) {
                case 0: spmv_coo_ser(a.row, a.col, a.value, a.rows, a.cols, a.nnz, x, result); break;
                case 1: spmv_ser(row_ptr, col, values, a.rows, a.cols, a.nnz, x, result); break;
                case 2: spmv_coo(a.row, a.col, a.value, a.rows, a.cols, a.nnz, x, result, locks); break;
                case 3: spmv(row_ptr, col, values, a.rows, a.cols, a.nnz, x, result); break;
                }
            }
            double elapsed = (omp_get_wtime() - start) / reps;
            double error = check_result(result, reference, a.rows);
            if (sample >= 0)
                printf("sample,%s,%d,%d,%.12g,%.12g\n", names[method],
                       omp_get_max_threads(), sample, elapsed, error);
        }
    }
    spmv(row_ptr, col, values, a.rows, a.cols, a.nnz, x, result);
    store_result(argv[3], result, a.rows);
    for (int r = 0; r < a.rows; ++r) omp_destroy_lock(&locks[r]);
    free(locks); free(reference); free(result); free(x);
    free(row_ptr); free(col); free(values);
    free(a.row); free(a.col); free(a.value);
    return EXIT_SUCCESS;
}
