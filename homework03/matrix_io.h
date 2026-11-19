#ifndef MATRIX_IO_H
#define MATRIX_IO_H

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif
#include "mmio.h"
#ifdef __cplusplus
}
#endif

typedef struct {
    int rows, cols, nnz;
    int *row, *col;
    double *value;
} CooMatrix;

static inline void fail(const char *message)
{
    fprintf(stderr, "%s\n", message);
    exit(EXIT_FAILURE);
}

static inline void *allocate_array(size_t count, size_t stride)
{
    if (count > SIZE_MAX / stride) fail("Array size overflow");
    void *p = malloc(count ? count * stride : 1);
    if (!p) fail("Out of memory");
    return p;
}

static inline CooMatrix read_matrix(const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f) fail("Cannot open matrix file");
    MM_typecode type;
    if (mm_read_banner(f, &type) != 0 || !mm_is_matrix(type) ||
        !mm_is_coordinate(type) || !(mm_is_real(type) || mm_is_integer(type) ||
        mm_is_pattern(type)) || !(mm_is_general(type) || mm_is_symmetric(type)))
        fail("Expected a real, integer or pattern coordinate matrix (general or symmetric)");

    CooMatrix matrix;
    int stored;
    if (mm_read_mtx_crd_size(f, &matrix.rows, &matrix.cols, &stored) != 0 ||
        matrix.rows < 0 || matrix.cols < 0 || stored < 0 ||
        (mm_is_symmetric(type) && matrix.rows != matrix.cols))
        fail("Invalid matrix dimensions");

    size_t capacity = mm_is_symmetric(type) ? 2 * (size_t)stored : (size_t)stored;
    matrix.row = (int *)allocate_array(capacity, sizeof(int));
    matrix.col = (int *)allocate_array(capacity, sizeof(int));
    matrix.value = (double *)allocate_array(capacity, sizeof(double));
    for (int k = 0; k < stored; ++k) {
        int row, col;
        double value = 1.0;
        int fields = mm_is_pattern(type) ? fscanf(f, "%d%d", &row, &col) :
                                         fscanf(f, "%d%d%lf", &row, &col, &value);
        if (fields != (mm_is_pattern(type) ? 2 : 3) ||
            row < 1 || row > matrix.rows || col < 1 || col > matrix.cols ||
            !isfinite(value))
            fail("Invalid coordinate entry");
        matrix.row[k] = row - 1;
        matrix.col[k] = col - 1;
        matrix.value[k] = value;
    }
    fclose(f);
    matrix.nnz = stored;
    if (mm_is_symmetric(type)) {
        for (int k = 0; k < stored; ++k) {
            if (matrix.row[k] == matrix.col[k]) continue;
            if (matrix.nnz == INT_MAX) fail("Too many expanded entries");
            int j = matrix.nnz++;
            matrix.row[j] = matrix.col[k];
            matrix.col[j] = matrix.row[k];
            matrix.value[j] = matrix.value[k];
        }
    }
    return matrix;
}

static inline double *read_vector(const char *path, int count)
{
    FILE *f = fopen(path, "r");
    int length;
    if (!f || fscanf(f, "%d", &length) != 1 || length != count)
        fail("Cannot read vector or its declared length differs from the matrix");
    double *v = (double *)allocate_array((size_t)count, sizeof(double));
    for (int k = 0; k < count; ++k)
        if (fscanf(f, "%lf", &v[k]) != 1 || !isfinite(v[k]))
            fail("Missing or non-finite vector entry");
    char extra;
    if (fscanf(f, " %c", &extra) == 1) fail("Vector contains extra entries");
    fclose(f);
    return v;
}

static inline void store_result(const char *path, const double *v, int count)
{
    FILE *f = fopen(path, "w");
    if (!f) fail("Cannot open output file");
    fprintf(f, "%d\n", count);
    for (int k = 0; k < count; ++k) fprintf(f, "%.10f\n", v[k]);
    if (fclose(f) != 0) fail("Cannot write output file");
}

static inline double check_result(const double *a, const double *b, int count)
{
    double max_error = 0;
    for (int k = 0; k < count; ++k) {
        double error = fabs(a[k] - b[k]);
        if (!isfinite(error) || error > 1e-6) {
            fprintf(stderr, "Result mismatch at row %d: %.17g vs %.17g\n", k, a[k], b[k]);
            exit(EXIT_FAILURE);
        }
        if (error > max_error) max_error = error;
    }
    return max_error;
}

#endif
