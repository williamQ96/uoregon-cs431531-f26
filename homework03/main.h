#ifndef MAIN_H
#define MAIN_H

#include <omp.h>

/* COO input indices are zero-based after reading the Matrix Market file. */
void convert_coo_to_csr(int *row_ind, int *col_ind, double *val, int m, int n,
                        int nnz, unsigned int **csr_row_ptr,
                        unsigned int **csr_col_ind, double **csr_vals);
void spmv_coo(int *row, int *col, double *val, int m, int n, int nnz,
              double *x, double *y, omp_lock_t *locks);
void spmv(unsigned int *row_ptr, unsigned int *col, double *val, int m, int n,
          int nnz, double *x, double *y);
void spmv_coo_ser(int *row, int *col, double *val, int m, int n, int nnz,
                  double *x, double *y);
void spmv_ser(unsigned int *row_ptr, unsigned int *col, double *val, int m, int n,
              int nnz, double *x, double *y);
#endif
