#include "main.h"
#include "matrix_io.h"
#include "spmv.h"

#include <algorithm>
#include <vector>

void convert_coo_to_csr(int *row, int *col, double *val, int m, int n, int nnz,
                        unsigned int **row_ptr, unsigned int **columns, double **values)
{
    (void)n;
    size_t rows = static_cast<size_t>(m);
    auto offsets = static_cast<unsigned int *>(allocate_array(rows + 1, sizeof(unsigned int)));
    auto cols = static_cast<unsigned int *>(allocate_array(nnz, sizeof(unsigned int)));
    auto data = static_cast<double *>(allocate_array(nnz, sizeof(double)));
    std::fill(offsets, offsets + rows + 1, 0);
    for (int k = 0; k < nnz; ++k) ++offsets[row[k] + 1];
    for (size_t r = 0; r < rows; ++r) offsets[r + 1] += offsets[r];
    std::vector<unsigned int> cursor(offsets, offsets + rows);
    for (int k = 0; k < nnz; ++k) {
        unsigned int j = cursor[row[k]]++;
        cols[j] = col[k];
        data[j] = val[k];
    }
    *row_ptr = offsets;
    *columns = cols;
    *values = data;
}

void convert_csr_to_ell(unsigned int *row_ptr, unsigned int *col, double *vals,
                        int m, int n, int nnz, unsigned int **ell_col,
                        double **ell_vals, int *width)
{
    (void)n;
    (void)nnz;
    unsigned int max_width = 0;
    for (int row = 0; row < m; ++row)
        max_width = std::max(max_width, row_ptr[row + 1] - row_ptr[row]);
    size_t slots = static_cast<size_t>(m) * max_width;
    auto cols = static_cast<unsigned int *>(allocate_array(slots, sizeof(unsigned int)));
    auto data = static_cast<double *>(allocate_array(slots, sizeof(double)));
    if (slots) {
        std::fill_n(cols, slots, UINT_MAX);
        std::fill_n(data, slots, 0.0);
    }
    for (int row = 0; row < m; ++row) {
        for (unsigned int k = row_ptr[row]; k < row_ptr[row + 1]; ++k) {
            size_t dst = static_cast<size_t>(k - row_ptr[row]) * m + row;
            cols[dst] = col[k];
            data[dst] = vals[k];
        }
    }
    *ell_col = cols;
    *ell_vals = data;
    *width = static_cast<int>(max_width);
}

static int parse_option(const char *value)
{
    char *end;
    long number = strtol(value, &end, 10);
    if (end == value || *end || number < 0 || number > INT_MAX)
        fail("Expected a nonnegative integer launch option");
    return static_cast<int>(number);
}

int main(int argc, char **argv)
{
    if (argc < 4 || argc > 6) {
        fprintf(stderr, "Usage: %s <matrix> <vector> <result> [threads [block-cap]]\n", argv[0]);
        return EXIT_FAILURE;
    }

    int threads = argc >= 5 ? parse_option(argv[4]) : 128;
    int block_cap = argc == 6 ? parse_option(argv[5]) : 0;
    configure_gpu_launch(threads, block_cap);
    CooMatrix a = read_matrix(argv[1]);
    double *x = read_vector(argv[2], a.cols);
    unsigned int *row_ptr, *csr_cols, *ell_cols;
    double *csr_values, *ell_values;
    int width;
    convert_coo_to_csr(a.row, a.col, a.value, a.rows, a.cols, a.nnz,
                        &row_ptr, &csr_cols, &csr_values);
    convert_csr_to_ell(row_ptr, csr_cols, csr_values, a.rows, a.cols, a.nnz,
                        &ell_cols, &ell_values, &width);
    printf("matrix,%d,%d,%d,%d\n", a.rows, a.cols, a.nnz, width);

    std::vector<double> reference(a.rows, 0.0), result(a.rows);
    for (int k = 0; k < a.nnz; ++k) reference[a.row[k]] += a.value[k] * x[a.col[k]];

    unsigned int *d_rows, *d_cols;
    double *d_values, *d_x, *d_y;
    allocate_csr_gpu(row_ptr, csr_cols, csr_values, a.rows, a.cols, a.nnz, x,
                      &d_rows, &d_cols, &d_values, &d_x, &d_y);
    spmv_gpu(d_rows, d_cols, d_values, a.rows, a.cols, a.nnz, d_x, d_y);
    get_result_gpu(d_y, result.data(), a.rows);
    printf("verified,csr_scalar,%.12g\n", check_result(result.data(), reference.data(), a.rows));
    spmv_gpu_2(d_rows, d_cols, d_values, a.rows, a.cols, a.nnz, d_x, d_y);
    get_result_gpu(d_y, result.data(), a.rows);
    printf("verified,csr_warp,%.12g\n", check_result(result.data(), reference.data(), a.rows));
    free_gpu(d_rows); free_gpu(d_cols); free_gpu(d_values); free_gpu(d_x); free_gpu(d_y);

    allocate_ell_gpu(ell_cols, ell_values, a.rows, a.cols, width, x,
                      &d_cols, &d_values, &d_x, &d_y);
    spmv_gpu_ell(d_cols, d_values, a.rows, width, a.nnz, d_x, d_y);
    get_result_gpu(d_y, result.data(), a.rows);
    printf("verified,ell,%.12g\n", check_result(result.data(), reference.data(), a.rows));
    store_result(argv[3], result.data(), a.rows);
    free_gpu(d_cols); free_gpu(d_values); free_gpu(d_x); free_gpu(d_y);

    free(a.row); free(a.col); free(a.value); free(x);
    free(row_ptr); free(csr_cols); free(csr_values); free(ell_cols); free(ell_values);
}
