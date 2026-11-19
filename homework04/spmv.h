#ifndef SPMV_H
#define SPMV_H

#include <cstddef>

/* A block cap of zero launches enough blocks for all rows. */
void configure_gpu_launch(int threads, int block_cap);
void spmv_gpu(unsigned int *row_ptr, unsigned int *col, double *vals,
              int m, int n, int nnz, double *x, double *y);
void spmv_gpu_2(unsigned int *row_ptr, unsigned int *col, double *vals,
                int m, int n, int nnz, double *x, double *y);
void spmv_gpu_ell(unsigned int *col, double *vals, int m, int width,
                  int nnz, double *x, double *y);
void allocate_csr_gpu(unsigned int *row_ptr, unsigned int *col, double *vals,
                      int m, int n, int nnz, double *x,
                      unsigned int **d_row, unsigned int **d_col,
                      double **d_vals, double **d_x, double **d_y);
void allocate_ell_gpu(unsigned int *col, double *vals, int m, int n,
                      int width, double *x, unsigned int **d_col,
                      double **d_vals, double **d_x, double **d_y);
void get_result_gpu(double *device, double *host, int m);
void free_gpu(void *device);
template <class T>
void CopyData(T *input, std::size_t count, std::size_t item_size, T **device);

#endif
