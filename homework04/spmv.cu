#include "spmv.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace {
int block_threads = 128;
int max_blocks = 0;
constexpr int warp_size = 32;
constexpr int warmups = 10;
constexpr int samples = 7;
constexpr int launches = 100;

void require_cuda(cudaError_t result, const char *operation)
{
    if (result == cudaSuccess) return;
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(result));
    std::exit(EXIT_FAILURE);
}

#define CUDA(call) require_cuda((call), #call)

unsigned int grid_size(int rows, int rows_per_block)
{
    size_t needed = (static_cast<size_t>(rows) + rows_per_block - 1) / rows_per_block;
    size_t blocks = std::max(size_t{1}, needed);
    if (max_blocks) blocks = std::min(blocks, static_cast<size_t>(max_blocks));
    return static_cast<unsigned int>(blocks);
}

template <class Launch>
void measure(const char *method, unsigned int blocks, Launch launch)
{
    cudaEvent_t start, stop;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&stop));
    for (int i = 0; i < warmups; ++i) launch();
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());
    for (int sample = 0; sample < samples; ++sample) {
        CUDA(cudaEventRecord(start));
        for (int i = 0; i < launches; ++i) launch();
        CUDA(cudaGetLastError());
        CUDA(cudaEventRecord(stop));
        CUDA(cudaEventSynchronize(stop));
        float ms;
        CUDA(cudaEventElapsedTime(&ms, start, stop));
        std::printf("sample,%s,%d,%d,%u,%d,%.12g\n", method, block_threads,
                    max_blocks, blocks, sample, static_cast<double>(ms) / (1000 * launches));
    }
    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(stop));
}

void allocate_output(double **device, int count)
{
    *device = nullptr;
    if (count) CUDA(cudaMalloc(device, static_cast<size_t>(count) * sizeof(double)));
}
} // namespace

void configure_gpu_launch(int threads, int block_cap)
{
    int device;
    cudaDeviceProp properties;
    CUDA(cudaGetDevice(&device));
    CUDA(cudaGetDeviceProperties(&properties, device));
    if (threads < warp_size || threads > properties.maxThreadsPerBlock ||
        threads % warp_size != 0 || block_cap < 0 || block_cap > properties.maxGridSize[0]) {
        std::fprintf(stderr, "Invalid block size or grid cap for this CUDA device\n");
        std::exit(EXIT_FAILURE);
    }
    block_threads = threads;
    max_blocks = block_cap;
    std::printf("gpu,%s,%d,%d.%d\n", properties.name, properties.multiProcessorCount,
                properties.major, properties.minor);
}

template <class T>
__global__ void spmv_kernel(unsigned int *row_ptr, unsigned int *col, T *vals,
                            int m, int n, int nnz, double *x, double *y)
{
    (void)n;
    (void)nnz;
    size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < static_cast<size_t>(m); row += stride) {
        double sum = 0;
        for (unsigned int k = row_ptr[row]; k < row_ptr[row + 1]; ++k)
            sum += vals[k] * x[col[k]];
        y[row] = sum;
    }
}

__global__ void spmv_kernel_warp(const unsigned int *row_ptr, const unsigned int *col,
                                 const double *vals, int m, const double *x, double *y)
{
    int lane = threadIdx.x % warp_size;
    size_t warps_per_block = blockDim.x / warp_size;
    size_t stride = warps_per_block * gridDim.x;
    for (size_t row = blockIdx.x * warps_per_block + threadIdx.x / warp_size;
         row < static_cast<size_t>(m); row += stride) {
        double sum = 0;
        for (size_t k = static_cast<size_t>(row_ptr[row]) + lane;
             k < row_ptr[row + 1]; k += warp_size)
            sum += vals[k] * x[col[k]];
        for (int offset = warp_size / 2; offset > 0; offset /= 2)
            sum += __shfl_down_sync(0xffffffffu, sum, offset);
        if (lane == 0) y[row] = sum;
    }
}

template <class T>
__global__ void spmv_kernel_ell(unsigned int *col, T *vals, int m, int width,
                                int nnz, double *x, double *y)
{
    (void)nnz;
    size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < static_cast<size_t>(m); row += stride) {
        double sum = 0;
        /* Adjacent threads access adjacent rows of the same slot. */
        for (int slot = 0; slot < width; ++slot) {
            size_t k = static_cast<size_t>(slot) * m + row;
            unsigned int column = col[k];
            if (column == UINT_MAX) break;
            sum += vals[k] * x[column];
        }
        y[row] = sum;
    }
}

void spmv_gpu(unsigned int *row_ptr, unsigned int *col, double *vals,
              int m, int n, int nnz, double *x, double *y)
{
    unsigned int blocks = grid_size(m, block_threads);
    measure("csr_scalar", blocks, [&] {
        spmv_kernel<<<blocks, block_threads>>>(row_ptr, col, vals, m, n, nnz, x, y);
    });
}

void spmv_gpu_2(unsigned int *row_ptr, unsigned int *col, double *vals,
                int m, int n, int nnz, double *x, double *y)
{
    (void)n;
    (void)nnz;
    unsigned int blocks = grid_size(m, block_threads / warp_size);
    measure("csr_warp", blocks, [&] {
        spmv_kernel_warp<<<blocks, block_threads>>>(row_ptr, col, vals, m, x, y);
    });
}

void spmv_gpu_ell(unsigned int *col, double *vals, int m, int width, int nnz,
                  double *x, double *y)
{
    unsigned int blocks = grid_size(m, block_threads);
    measure("ell", blocks, [&] {
        spmv_kernel_ell<<<blocks, block_threads>>>(col, vals, m, width, nnz, x, y);
    });
}

template <class T>
void CopyData(T *input, size_t count, size_t item_size, T **device)
{
    *device = nullptr;
    if (count == 0) return;
    if (item_size != sizeof(T) || count > std::numeric_limits<size_t>::max() / sizeof(T)) {
        std::fprintf(stderr, "Invalid CUDA copy size\n");
        std::exit(EXIT_FAILURE);
    }
    size_t bytes = count * item_size;
    T *pinned = nullptr;
    CUDA(cudaMallocHost(&pinned, bytes));
    std::memcpy(pinned, input, bytes);
    CUDA(cudaMalloc(device, bytes));

    cudaEvent_t start, stop;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&stop));
    CUDA(cudaEventRecord(start));
    CUDA(cudaMemcpyAsync(*device, pinned, bytes, cudaMemcpyHostToDevice));
    CUDA(cudaEventRecord(stop));
    CUDA(cudaEventSynchronize(stop));
    float ms;
    CUDA(cudaEventElapsedTime(&ms, start, stop));
    std::printf("copy_h2d,%zu,%.9g,%.9g\n", bytes, ms, bytes / (1e6 * ms));
    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(stop));
    CUDA(cudaFreeHost(pinned));
}

void allocate_csr_gpu(unsigned int *row_ptr, unsigned int *col, double *vals,
                      int m, int n, int nnz, double *x,
                      unsigned int **d_row, unsigned int **d_col,
                      double **d_vals, double **d_x, double **d_y)
{
    CopyData(row_ptr, static_cast<size_t>(m) + 1, sizeof(*row_ptr), d_row);
    CopyData(col, nnz, sizeof(*col), d_col);
    CopyData(vals, nnz, sizeof(*vals), d_vals);
    CopyData(x, n, sizeof(*x), d_x);
    allocate_output(d_y, m);
}

void allocate_ell_gpu(unsigned int *col, double *vals, int m, int n,
                      int width, double *x, unsigned int **d_col,
                      double **d_vals, double **d_x, double **d_y)
{
    size_t slots = static_cast<size_t>(m) * width;
    CopyData(col, slots, sizeof(*col), d_col);
    CopyData(vals, slots, sizeof(*vals), d_vals);
    CopyData(x, n, sizeof(*x), d_x);
    allocate_output(d_y, m);
}

void get_result_gpu(double *device, double *host, int m)
{
    if (m) CUDA(cudaMemcpy(host, device, static_cast<size_t>(m) * sizeof(double),
                           cudaMemcpyDeviceToHost));
}

void free_gpu(void *device)
{
    if (device) CUDA(cudaFree(device));
}
