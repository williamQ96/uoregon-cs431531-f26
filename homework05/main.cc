#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <omp.h>
#include <mpi.h>
#include <math.h>
#include "main.h"

#define MAX_FILENAME 256
#define MAX_NUM_LENGTH 100

#define NUM_TIMERS       7
#define LOAD_TIME        0
#define VEC_BCAST_TIME   1
#define MAT_SCATTER_TIME 2
#define LOCK_INIT_TIME   3
#define SPMV_COO_TIME    4
#define RES_REDUCE_TIME  5
#define STORE_TIME       6


int main(int argc, char** argv)
{
    // Read the sparse matrix and store it in row_ind, col_ind, and val,
    // also known as co-ordinate format (COO).
    int m = 0;
    int n = 0;
    int nnz = 0;
    int* row_ind = nullptr;
    int* col_ind = nullptr;
    double* val = nullptr;
    double* vector_x = nullptr;
	double* res1;
	double* res2;
	double* res3;

	// timer
    double start;
    double end;

    // program info
    usage(argc, argv);


    double timer[NUM_TIMERS];
    for(unsigned int i = 0; i < NUM_TIMERS; i++) {
        timer[i] = 0.0;
    }
 

    // Initialize MPI
    int provided = MPI_THREAD_SINGLE;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) {
        fprintf(stderr, "MPI runtime does not support MPI_THREAD_FUNNELED\n");
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        return EXIT_FAILURE;
    }

    // Current rank's ID
    int world_rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    // Total number of ranks
    int world_size;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    // Rank 0 loads the sparse matrix from a file and distributes it
    if(world_rank == 0) {
        start = MPI_Wtime();

        // Read the sparse matrix file name
        char matrixName[MAX_FILENAME];
        strcpy(matrixName, argv[1]);
        int is_symmetric = 0;
        read_info(matrixName, &is_symmetric);

        int ret;
        MM_typecode matcode;

        // load and expand sparse matrix from file (if symmetric)
        fprintf(stdout, "Matrix file name: %s ... ", matrixName);

        ret = mm_read_mtx_crd(matrixName, &m, &n, &nnz, &row_ind, &col_ind, 
                              &val, &matcode);
        check_mm_ret(ret);
        if(is_symmetric) {
            expand_symmetry(m, n, &nnz, &row_ind, &col_ind, &val);
        }

        // Load the input vector file
        char vectorName[MAX_FILENAME];
        strcpy(vectorName, argv[2]);
        fprintf(stdout, "Vector file name: %s ... ", vectorName);
        unsigned int vector_size;
        read_vector(vectorName, &vector_x, &vector_size);
        assert((unsigned int) n == vector_size);
        fprintf(stdout, "file loaded\n");

        end = MPI_Wtime();
        timer[LOAD_TIME] = end - start;

    } 


	#if 1
	// Calculate SpMV using naive distributed COO
	spmv_coo_naive(world_rank, world_size, row_ind, col_ind, val, m, n, nnz, 
				   vector_x, &res1, timer);

    // Store the calculated vector in a file, one element per line.
    if(world_rank == 0) {
        start = MPI_Wtime();
        char resName[MAX_FILENAME];
        strcpy(resName, argv[3]); 
        fprintf(stdout, "Result file name: %s ... ", resName);
        store_result(resName, res1, m);
        free(res1);
        fprintf(stdout, "file saved\n");
        end = MPI_Wtime();
        timer[STORE_TIME] = end - start;
    }

    // print timer
    if(world_rank == 0) {
        print_time(timer);
    }
	#endif

	#if 0
	// Calculate SpMV using 2-D grid of processors and COO
	spmv_coo_2d(world_rank, world_size, row_ind, col_ind, val, m, n, nnz,
				vector_x, &res2, timer);

    // Store the calculated vector in a file, one element per line.
    if(world_rank == 0) {
        start = MPI_Wtime();
        char resName[MAX_FILENAME];
        strcpy(resName, argv[3]); 
        fprintf(stdout, "Result file name: %s ... ", resName);
        store_result(resName, res2, m);
        fprintf(stdout, "file saved\n");
        end = MPI_Wtime();
        timer[STORE_TIME] = end - start;
    }

    // print timer
    if(world_rank == 0) {
        print_time(timer);
    }
	free(res2);
	#endif

    MPI_Finalize();

    return 0;
}


/* This function checks the number of input parameters to the program to make 
   sure it is correct. If the number of input parameters is incorrect, it 
   prints out a message on how to properly use the program.
   input parameters:
       int    argc
       char** argv 
   return parameters:
       none
 */
void usage(int argc, char** argv)
{
    if(argc < 4) {
        fprintf(stderr, "usage: %s <matrix> <vector> <result>\n", argv[0]);
        exit(EXIT_FAILURE);
    } 
}

/* This function prints out information about a sparse matrix
   input parameters:
       char*       fileName    name of the sparse matrix file
       MM_typecode matcode     matrix information
       int         m           # of rows
       int         n           # of columns
       int         nnz         # of non-zeros
   return paramters:
       none
 */
void print_matrix_info(char* fileName, MM_typecode matcode, 
                       int m, int n, int nnz)
{
    fprintf(stdout, "-----------------------------------------------------\n");
    fprintf(stdout, "Matrix name:     %s\n", fileName);
    fprintf(stdout, "Matrix size:     %d x %d => %d\n", m, n, nnz);
    fprintf(stdout, "-----------------------------------------------------\n");
    fprintf(stdout, "Is matrix:       %d\n", mm_is_matrix(matcode));
    fprintf(stdout, "Is sparse:       %d\n", mm_is_sparse(matcode));
    fprintf(stdout, "-----------------------------------------------------\n");
    fprintf(stdout, "Is complex:      %d\n", mm_is_complex(matcode));
    fprintf(stdout, "Is real:         %d\n", mm_is_real(matcode));
    fprintf(stdout, "Is integer:      %d\n", mm_is_integer(matcode));
    fprintf(stdout, "Is pattern only: %d\n", mm_is_pattern(matcode));
    fprintf(stdout, "-----------------------------------------------------\n");
    fprintf(stdout, "Is general:      %d\n", mm_is_general(matcode));
    fprintf(stdout, "Is symmetric:    %d\n", mm_is_symmetric(matcode));
    fprintf(stdout, "Is skewed:       %d\n", mm_is_skew(matcode));
    fprintf(stdout, "Is hermitian:    %d\n", mm_is_hermitian(matcode));
    fprintf(stdout, "-----------------------------------------------------\n");

}


/* This function checks the return value from the matrix read function, 
   mm_read_mtx_crd(), and provides descriptive information.
   input parameters:
       int ret    return value from the mm_read_mtx_crd() function
   return paramters:
       none
 */
void check_mm_ret(int ret)
{
    switch(ret)
    {
        case MM_COULD_NOT_READ_FILE:
            fprintf(stderr, "Error reading file.\n");
            exit(EXIT_FAILURE);
            break;
        case MM_PREMATURE_EOF:
            fprintf(stderr, "Premature EOF (not enough values in a line).\n");
            exit(EXIT_FAILURE);
            break;
        case MM_NOT_MTX:
            fprintf(stderr, "Not Matrix Market format.\n");
            exit(EXIT_FAILURE);
            break;
        case MM_NO_HEADER:
            fprintf(stderr, "No header information.\n");
            exit(EXIT_FAILURE);
            break;
        case MM_UNSUPPORTED_TYPE:
            fprintf(stderr, "Unsupported type (not a matrix).\n");
            exit(EXIT_FAILURE);
            break;
        case MM_LINE_TOO_LONG:
            fprintf(stderr, "Too many values in a line.\n");
            exit(EXIT_FAILURE);
            break;
        case MM_COULD_NOT_WRITE_FILE:
            fprintf(stderr, "Error writing to a file.\n");
            exit(EXIT_FAILURE);
            break;
        case 0:
            fprintf(stdout, "file loaded.\n");
            break;
        default:
            fprintf(stdout, "Error - should not be here.\n");
            exit(EXIT_FAILURE);
            break;

    }
}

/* This function reads information about a sparse matrix using the 
   mm_read_banner() function and printsout information using the
   print_matrix_info() function.
   input parameters:
       char*       fileName    name of the sparse matrix file
   return paramters:
       none
 */
void read_info(char* fileName, int* is_sym)
{
    FILE* fp;
    MM_typecode matcode;
    int m;
    int n;
    int nnz;

    if((fp = fopen(fileName, "r")) == NULL) {
        fprintf(stderr, "Error opening file: %s\n", fileName);
        exit(EXIT_FAILURE);
    }

    if(mm_read_banner(fp, &matcode) != 0)
    {
        fprintf(stderr, "Error processing Matrix Market banner.\n");
        exit(EXIT_FAILURE);
    } 

    if(mm_read_mtx_crd_size(fp, &m, &n, &nnz) != 0) {
        fprintf(stderr, "Error reading size.\n");
        exit(EXIT_FAILURE);
    }

    print_matrix_info(fileName, matcode, m, n, nnz);
    *is_sym = mm_is_symmetric(matcode);

    fclose(fp);
}

#if 0
/* This function converts a sparse matrix stored in COO format to CSR format.
   input parameters:
       int*	row_ind		list or row indices (per non-zero)
       int*	col_ind		list or col indices (per non-zero)
       double*	val		list or values  (per non-zero)
       int	m		# of rows
       int	n		# of columns
       int	n		# of non-zeros
   output parameters:
       unsigned int** 	csr_row_ptr	pointer to row pointers (per row)
       unsigned int** 	csr_col_ind	pointer to column indices (per non-zero)
       double** 	csr_vals	pointer to values (per non-zero)
   return paramters:
       none
 */
void convert_coo_to_csr(int* row_ind, int* col_ind, double* val, 
                        int m, int n, int nnz,
                        unsigned int** csr_row_ptr, unsigned int** csr_col_ind,
                        double** csr_vals)

{
}
#endif

/* Reads in a vector from file.
   input parameters:
       char*	fileName	name of the file containing the vector
   output parameters:
       double**	vector		pointer to the vector
       int*	vecSize 	pointer to # elements in the vector
   return parameters:
       none
 */
void read_vector(char* fileName, double** vector, unsigned int* vecSize)
{
    FILE* fp = fopen(fileName, "r");
    assert(fp);
    char line[MAX_NUM_LENGTH];    
    fgets(line, MAX_NUM_LENGTH, fp);
    fclose(fp);

    unsigned int vector_size = atoi(line);
    double* vector_ = (double*) malloc(sizeof(double) * vector_size);

    fp = fopen(fileName, "r");
    assert(fp); 
    // first read the first line to get the # elements
    fgets(line, MAX_NUM_LENGTH, fp);

    unsigned int index = 0;
    while(fgets(line, MAX_NUM_LENGTH, fp) != NULL) {
        vector_[index] = atof(line); 
        index++;
    }

    fclose(fp);
    assert((unsigned int) index == vector_size);

    *vector = vector_;
    *vecSize = vector_size;
}

/* SpMV function for COO stored sparse matrix
 */
void spmv_coo(int* row_ind, int* col_ind, double* vals, 
              int m, int n, int nnz, double* vector_x, double *res, 
              omp_lock_t* writelock)
{
    // first initialize res to 0
    #pragma omp parallel for schedule(static)
    for(int i = 0; i < m; i++) {
        res[i] = 0.0;
    }

    // calculate spmv
    #pragma omp parallel for schedule(static)
    for(int i = 0; i < nnz; i++) {
        double tmp = vals[i] * vector_x[col_ind[i] - 1];
        omp_set_lock(&(writelock[row_ind[i] - 1]));
        res[row_ind[i] - 1] += tmp;
        omp_unset_lock(&(writelock[row_ind[i] - 1]));
    }
}


/* Save result vector in a file
 */
void store_result(char *fileName, double* res, int m)
{
    FILE* fp = fopen(fileName, "w");
    assert(fp);

    fprintf(fp, "%d\n", m);
    for(int i = 0; i < m; i++) {
        fprintf(fp, "%0.10f\n", res[i]);
    }

    fclose(fp);
}

/* Print timing information 
 */
void print_time(double timer[])
{
    fprintf(stdout, "Module\t\tTime\n");
    fprintf(stdout, "Load\t\t");
    fprintf(stdout, "%f\n", timer[LOAD_TIME]);
    fprintf(stdout, "Vec Bcast\t");
    fprintf(stdout, "%f\n", timer[VEC_BCAST_TIME]);
    fprintf(stdout, "Mat Scatter\t");
    fprintf(stdout, "%f\n", timer[MAT_SCATTER_TIME]);
    fprintf(stdout, "Lock Init\t");
    fprintf(stdout, "%f\n", timer[LOCK_INIT_TIME]);
    fprintf(stdout, "COO SpMV\t");
    fprintf(stdout, "%f\n", timer[SPMV_COO_TIME]);
    fprintf(stdout, "Res Reduce\t");
    fprintf(stdout, "%f\n", timer[RES_REDUCE_TIME]);
    fprintf(stdout, "Store\t\t");
    fprintf(stdout, "%f\n", timer[STORE_TIME]);
}

void expand_symmetry(int m, int n, int* nnz_, int** row_ind, int** col_ind, 
                     double** val)
{
    fprintf(stdout, "Expanding symmetric matrix ... ");
    int nnz = *nnz_;

    // first, count off-diagonal non-zeros
    int not_diag = 0;
    for(int i = 0; i < nnz; i++) {
        if((*row_ind)[i] != (*col_ind)[i]) {
            not_diag++;
        }
    }

    int* _row_ind = (int*) malloc(sizeof(int) * (nnz + not_diag));
    assert(_row_ind);
    int* _col_ind = (int*) malloc(sizeof(int) * (nnz + not_diag));
    assert(_col_ind);
    double* _val = (double*) malloc(sizeof(double) * (nnz + not_diag));
    assert(_val);

    memcpy(_row_ind, *row_ind, sizeof(int) * nnz);
    memcpy(_col_ind, *col_ind, sizeof(int) * nnz);
    memcpy(_val, *val, sizeof(double) * nnz);
    int index = nnz;
    for(int i = 0; i < nnz; i++) {
        if((*row_ind)[i] != (*col_ind)[i]) {
            _row_ind[index] = (*col_ind)[i];
            _col_ind[index] = (*row_ind)[i];
            _val[index] = (*val)[i];
            index++;
        }
    }
    assert(index == (nnz + not_diag));

    free(*row_ind);
    free(*col_ind);
    free(*val);

    *row_ind = _row_ind;
    *col_ind = _col_ind;
    *val = _val;
    *nnz_ = nnz + not_diag;

    fprintf(stdout, "done\n");
    fprintf(stdout, "  Total # of non-zeros is %d\n", nnz + not_diag);
}

void init_locks(omp_lock_t** locks, int m)
{
    omp_lock_t* _locks = (omp_lock_t*) malloc(sizeof(omp_lock_t) * m);
    assert(_locks);
    for(int i = 0; i < m; i++) {
        omp_init_lock(&(_locks[i]));
    }
    *locks = _locks;
}

void destroy_locks(omp_lock_t* locks, int m)
{
    assert(locks);
    for(int i = 0; i < m; i++) {
        omp_destroy_lock(&(locks[i]));
    }
    free(locks);
}



void spmv_coo_naive(int world_rank, int world_size, int* row_ind, int* col_ind,
                    double* val, int m, int n, int nnz, double* vector_x,
                    double** res, double timer[])
{
    const bool root = world_rank == 0;
    const MPI_Comm comm = MPI_COMM_WORLD;
    auto allocate = [comm](size_t count, size_t item_size) {
        void* buffer = count > SIZE_MAX / item_size ? nullptr :
                       malloc(count == 0 ? 1 : count * item_size);
        if (!buffer) {
            fprintf(stderr, "Cannot allocate distributed SpMV buffer\n");
            MPI_Abort(comm, EXIT_FAILURE);
            exit(EXIT_FAILURE);
        }
        return buffer;
    };

    int dimensions[3] = {m, n, nnz};
    int threads = 1;
    #pragma omp parallel
    {
        #pragma omp single
        threads = omp_get_num_threads();
    }

    double phase[6] = {};
    MPI_Barrier(comm);
    const double whole_start = MPI_Wtime();
    MPI_Bcast(dimensions, 3, MPI_INT, 0, comm);
    m = dimensions[0];
    n = dimensions[1];
    nnz = dimensions[2];
    if (!root) vector_x = static_cast<double*>(allocate(n, sizeof(double)));
    MPI_Bcast(vector_x, n, MPI_DOUBLE, 0, comm);
    phase[0] = MPI_Wtime() - whole_start;

    double start = MPI_Wtime();
    const int base = nnz / world_size;
    const int remainder = nnz % world_size;
    const int local_nnz = base + (world_rank < remainder);
    int* counts = nullptr;
    int* offsets = nullptr;
    int* local_rows = row_ind;
    int* local_cols = col_ind;
    double* local_vals = val;

    if (root) {
        counts = static_cast<int*>(allocate(world_size, sizeof(int)));
        offsets = static_cast<int*>(allocate(world_size, sizeof(int)));
        int offset = 0;
        for (int rank = 0; rank < world_size; ++rank) {
            counts[rank] = base + (rank < remainder);
            offsets[rank] = offset;
            offset += counts[rank];
        }
    } else {
        local_rows = static_cast<int*>(allocate(local_nnz, sizeof(int)));
        local_cols = static_cast<int*>(allocate(local_nnz, sizeof(int)));
        local_vals = static_cast<double*>(allocate(local_nnz, sizeof(double)));
    }

    // Rank 0's slice already starts at offset 0. Every other rank gets
    // exactly its own count, including zero when there are more ranks than entries.
    MPI_Scatterv(row_ind, counts, offsets, MPI_INT,
                 root ? MPI_IN_PLACE : local_rows, local_nnz, MPI_INT, 0, comm);
    MPI_Scatterv(col_ind, counts, offsets, MPI_INT,
                 root ? MPI_IN_PLACE : local_cols, local_nnz, MPI_INT, 0, comm);
    MPI_Scatterv(val, counts, offsets, MPI_DOUBLE,
                 root ? MPI_IN_PLACE : local_vals, local_nnz, MPI_DOUBLE, 0, comm);
    phase[1] = MPI_Wtime() - start;

    start = MPI_Wtime();
    omp_lock_t* locks = nullptr;
    if (m > 0) init_locks(&locks, m);
    phase[2] = MPI_Wtime() - start;

    start = MPI_Wtime();
    double* partial = static_cast<double*>(allocate(m, sizeof(double)));
    // The starter's local COO routine expects one-based matrix indices.
    if (m > 0)
        spmv_coo(local_rows, local_cols, local_vals, m, n, local_nnz,
                 vector_x, partial, locks);
    phase[3] = MPI_Wtime() - start;

    start = MPI_Wtime();
    *res = root ? static_cast<double*>(allocate(m, sizeof(double))) : nullptr;
    MPI_Reduce(partial, *res, m, MPI_DOUBLE, MPI_SUM, 0, comm);
    phase[4] = MPI_Wtime() - start;
    phase[5] = MPI_Wtime() - whole_start;

    // Report maxima over ranks, outside the timed distributed operation.
    double max_phase[6] = {};
    int min_threads = 0, max_threads = 0;
    MPI_Reduce(phase, max_phase, 6, MPI_DOUBLE, MPI_MAX, 0, comm);
    MPI_Reduce(&threads, &min_threads, 1, MPI_INT, MPI_MIN, 0, comm);
    MPI_Reduce(&threads, &max_threads, 1, MPI_INT, MPI_MAX, 0, comm);
    if (root) {
        timer[VEC_BCAST_TIME] = max_phase[0];
        timer[MAT_SCATTER_TIME] = max_phase[1];
        timer[LOCK_INIT_TIME] = max_phase[2];
        timer[SPMV_COO_TIME] = max_phase[3];
        timer[RES_REDUCE_TIME] = max_phase[4];
        printf("mpi_sample,%d,%d,%d,%d,%d,%d,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g\n",
               world_size, min_threads, max_threads, m, n, nnz, max_phase[0],
               max_phase[1], max_phase[2], max_phase[3], max_phase[4], max_phase[5]);
    }

    if (locks) destroy_locks(locks, m);
    free(partial);
    free(local_rows);
    free(local_cols);
    free(local_vals);
    free(vector_x);
    free(counts);
    free(offsets);
    // The caller owns the reduced result on rank 0 and frees it after writing.
}

#if 0
void spmv_coo_2d(int world_rank, int world_size, int* row_ind, int* col_ind, 
                 double* val, int m, int n, int nnz, double* vector_x,
                 double** res, double timer[])
{
	// FILL IN YOUR CODE HERE
}
#endif






