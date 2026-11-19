#ifndef MAIN_H
#define MAIN_H

void convert_coo_to_csr(int *row, int *col, double *val, int m, int n, int nnz,
                        unsigned int **row_ptr, unsigned int **columns, double **values);
void convert_csr_to_ell(unsigned int *row_ptr, unsigned int *col, double *vals,
                        int m, int n, int nnz, unsigned int **ell_col,
                        double **ell_vals, int *width);

#endif
