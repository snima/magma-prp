/*
    -- MAGMA (version 2.0) --
       Univ. of Tennessee, Knoxville
       Univ. of California, Berkeley
       Univ. of Colorado, Denver
       @date

       @author Azzam Haidar
       @author Tingxing Dong
       @author Ahmad Abdelfattah
       @author Nima Sahraneshinsamani (Universitat Jaume I)
       @author Sandra Catalan (Universitat Jaume I)
       @author Jose R. Herrero (Universitat Politecnica de Catalunya)

       FP16 version of the native row swaps in zlaswp_batched.cu and
       zlaswp_device.cuh.
*/
#include <cuda.h>    // for CUDA_VERSION
#include "magma_internal.h"
#include "batched_kernel_param.h"

#if CUDA_VERSION >= 7500 || defined(MAGMA_HAVE_HIP)

#define SWP_WIDTH 4    // number of columns per thread block

/******************************************************************************/
// Applies the row interchanges of a panel to SWP_WIDTH columns.
// pivinfo is set up by setup_pivinfo; dA(1:height, :) is stored in dout.
// Rows of dA below the panel are replaced in place.
// Data path: thread t reads the row that goes to row t of the panel from
// global memory into shared memory, and after the barrier writes it to dout.
static __device__
void hlaswp_rowparallel_devfunc(
    int n, int width, int height,
    magmaHalf *dA, int lda,
    magmaHalf *dout, int ldo,
    magma_int_t* pivinfo)
{
    extern __shared__ magmaHalf shared_data[];

    const int row = threadIdx.x;
    dA   += size_t(SWP_WIDTH) * blockIdx.x * lda;
    dout += size_t(SWP_WIDTH) * blockIdx.x * ldo;
    width = min(width, n - int(blockIdx.x)*SWP_WIDTH);

    if (row < height) {
        const int from = pivinfo[row] - 1;
        const int replacement = pivinfo[from] - 1;
        #pragma unroll
        for (int j = 0; j < width; ++j) {
            shared_data[row + j*height] = dA[from + j*lda];
            // Rows within the panel are copied back after the barrier.
            if (from >= height) {
                dA[from + j*lda] = dA[replacement + j*lda];
            }
        }
    }
    __syncthreads();

    if (row < height) {
        #pragma unroll
        for (int j = 0; j < width; ++j) {
            dout[row + j*ldo] = shared_data[row + j*height];
        }
    }
}


/******************************************************************************/
__global__
void hlaswp_rowparallel_kernel(
    int n, int width, int height,
    magmaHalf *dinput, int ldi,
    magmaHalf *doutput, int ldo,
    magma_int_t* pivinfo)
{
    hlaswp_rowparallel_devfunc(n, width, height, dinput, ldi, doutput, ldo, pivinfo);
}


/***************************************************************************//**
    Applies the row interchanges k1+1 to k2 of a panel factorization to
    n columns in FP16, in parallel, like magma_slaswp_rowparallel_native.
    Rows 0 to k2-k1-1 are written to output; the other rows are swapped
    in place in input. pivinfo is set up by setup_pivinfo.
    k2-k1 must not exceed MAX_NTHREADS.

    @ingroup magma_laswp
*******************************************************************************/
extern "C" void
magma_hlaswp_rowparallel_native(
    magma_int_t n,
    magmaHalf* input, magma_int_t ldi,
    magmaHalf* output, magma_int_t ldo,
    magma_int_t k1, magma_int_t k2,
    magma_int_t *pivinfo,
    magma_queue_t queue)
{
    if (n <= 0) return;
    int height = k2-k1;
    if (height <= 0) return;
    if (height > MAX_NTHREADS) {
        fprintf( stderr, "%s: height=%lld > %lld, not supported\n",
                 __func__, (long long) height, (long long) MAX_NTHREADS );
        return;
    }

    int blocks = magma_ceildiv( n, SWP_WIDTH );
    int width  = min( n, magma_int_t(SWP_WIDTH) );
    dim3 grid(blocks, 1, 1);
    size_t shmem = sizeof(magmaHalf) * height * width;
    hlaswp_rowparallel_kernel
        <<< grid, height, shmem, queue->cuda_stream() >>>
        ( n, width, height, input, ldi, output, ldo, pivinfo );
}

#endif // CUDA_VERSION >= 7500 || defined(MAGMA_HAVE_HIP)
