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

#define SWP_WIDTH 4          // number of columns per thread block
#define HLASWP_COL_NTH 32    // threads per thread block for hlaswp_columnserial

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


/******************************************************************************/
// Swaps the rows k1 to k2 (0-based) of the transposed matrix with rows
// dipiv[k] - 1, one column of dA per thread: row i of the transposed
// matrix is stored at dA + i*lda, as in zlaswp_columnserial_devfunc.
// Rows are swapped in increasing order if k1 <= k2, else in decreasing order.
__global__
void hlaswp_columnserial_kernel(
    int n, magmaHalf *dA, int lda,
    int k1, int k2, const magma_int_t* dipiv)
{
    const int tid = threadIdx.x + blockDim.x*blockIdx.x;
    if (tid >= n) return;

    const int inc = (k1 <= k2 ? 1 : -1);
    for (int i1 = k1; i1 != k2 + inc; i1 += inc) {
        const int i2 = dipiv[i1] - 1;  // Fortran index
        if (i2 != i1) {
            const magmaHalf a1 = dA[size_t(i1)*lda + tid];
            dA[size_t(i1)*lda + tid] = dA[size_t(i2)*lda + tid];
            dA[size_t(i2)*lda + tid] = a1;
        }
    }
}


/***************************************************************************//**
    Applies the row interchanges k1 to k2 in dipiv to the n columns of an FP16
    matrix stored by rows, i.e., swaps the rows k1 and dipiv(k1) of A^T,
    then k1+1 and dipiv(k1+1), ..., like magma_slaswp_columnserial.
    Each thread swaps one column of the stored matrix.

    Arguments
    ---------
    @param[in]
    n       INTEGER
            The number of entries in each row of the stored matrix.

    @param[in,out]
    dA      HALF array on the GPU, dimension (LDA,*)
            Row i (1-based) of the stored matrix starts at dA + (i-1)*lda.

    @param[in]
    lda     INTEGER
            The stride between rows of the stored matrix.  LDA >= N.

    @param[in]
    k1      INTEGER
            The first element of dipiv to apply (1-based).

    @param[in]
    k2      INTEGER
            The last element of dipiv to apply (1-based).
            If k1 > k2, the interchanges are applied in reverse order.

    @param[in]
    dipiv   INTEGER array on the GPU, dimension (max(k1,k2))
            The 1-based pivot indices.

    @param[in]
    queue   magma_queue_t
            Queue to execute in.

    @ingroup magma_laswp
*******************************************************************************/
extern "C" void
magma_hlaswp_columnserial(
    magma_int_t n, magmaHalf_ptr dA, magma_int_t lda,
    magma_int_t k1, magma_int_t k2,
    magma_int_t *dipiv, magma_queue_t queue)
{
    if (n <= 0 || k1 < 1 || k2 < 1) return;

    dim3 threads( HLASWP_COL_NTH, 1, 1 );
    dim3 grid( magma_ceildiv( n, HLASWP_COL_NTH ), 1, 1 );
    hlaswp_columnserial_kernel
        <<< grid, threads, 0, queue->cuda_stream() >>>
        ( n, dA, lda, k1-1, k2-1, dipiv );
}

#endif // CUDA_VERSION >= 7500 || defined(MAGMA_HAVE_HIP)
