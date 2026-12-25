/*
    -- MAGMA (version 2.0) --
       Univ. of Tennessee, Knoxville
       Univ. of California, Berkeley
       Univ. of Colorado, Denver
       @date

       @author Nima Sahraneshinsamani (Universitat Jaume I)
       @author Jose I. Aliaga (Universitat Jaume I)
       @author Sandra Catalan (Universitat Jaume I)
       @author Jose R. Herrero (Universitat Politecnica de Catalunya)

       Kernels for the column-wise dynamic scaling in the FP16 LU factorization
       of magma_dhgetrf_expert_native: columns that could overflow in the next
       block update are first multiplied by a power of two. See
       control/hgetrf_dynscale.h. The triangular solves are in htrsm.cu, and
       the rank-1 updates in hgetf2_native_kernel.cu.
*/
#include <cuda.h>    // for CUDA_VERSION
#include "magma_internal.h"
#include "hgetrf_dynscale.h"
#include "hgetrf_dynscale.cuh"

#if CUDA_VERSION >= 7500 || defined(MAGMA_HAVE_HIP)

#define PANEL_NTH   128     // threads per column in the panel
#define TRAIL_NTH   64      // columns per thread block in the trailing matrix
#define TRAIL_ROWS  512     // rows per thread block in the trailing matrix

/******************************************************************************/
// One thread block per column of the panel.
__global__ void
hgetrf_dynscale_panel_kernel(
    int m, int k, int ib, magmaHalf *dA, int ldda,
    magma_hgetrf_dynscale_t state, float growth )
{
    __shared__ float red[PANEL_NTH];
    const int tx = threadIdx.x;
    const int c  = blockIdx.x;
    dA += (size_t)c*ldda + tx;

    // factor of the triangular solve, for the rows outside of U12
    const float step = state.dstep[c];
    float s     = 1.0f;     // factor for all rows
    float bound = state.dbound[c]*step + HGETRF_ETA_RANK1;
    float sum   = state.dsum[c];
    const int first = k + ib;
    if (bound + sum > HGETRF_MAX_BLOCK) {
        // replace the bound by the largest entry
        red[tx] = amax_thread( magma_ceildiv( m - first - tx, PANEL_NTH ), dA + first, PANEL_NTH );
        __syncthreads();
        for (int l = PANEL_NTH/2; l > 0; l >>= 1) {
            if (tx < l) red[tx] = max_nan( red[tx], red[tx + l] );
            __syncthreads();
        }
        bound = red[0]*step + HGETRF_ETA_RANK1;
        if (bound + sum > HGETRF_MAX_BLOCK && isfinite( bound + sum )) {
            s     = pow2_to_one( bound + sum );
            bound = bound*s + HGETRF_ETA_RANK1;
            sum   = sum*s + ib*HGETRF_ETA_RANK1;
        }
        __syncthreads();
    }
    if (step*s != 1.0f) {
        scal_thread( magma_ceildiv( k - tx, PANEL_NTH ), step*s, dA, PANEL_NTH );
        scal_thread( magma_ceildiv( m - first - tx, PANEL_NTH ), step*s, dA + first, PANEL_NTH );
        if (s != 1.0f) {
            scal_thread( magma_ceildiv( ib - tx, PANEL_NTH ), s, dA + k, PANEL_NTH );
        }
        if (tx == 0) record_factor( c, step*s, state );
    }
    if (tx == 0) state.dbound[c] = growth*(bound + sum) + HGETRF_ETA_BLOCK;
}

/***************************************************************************//**
    Purpose
    -------
    Column-wise dynamic scaling before the update A22 = A22 - L21 * U12 in a
    panel that is stored by columns. Since |L21| <= 1, the entries of column c
    of A22 are at most
        B_c = dbound[c] + dsum[c],    dsum[c] = sum_i |U12(i,c)|,
    during the update, except for rounding. If B_c > HGETRF_MAX_BLOCK, dbound[c]
    is replaced by the largest entry of the column, and if B_c is still too
    large, the whole column is multiplied by a power of two, such that B_c <= 1.
    The factor dstep[c] of the triangular solve is applied to the rows outside of
    U12 at the same time.
    On exit, dbound[c] is a bound for the updated column. The columns of A22 are
    read only if the first test fails.

    @param[in]
    m       INTEGER
            The number of rows of the panel.

    @param[in]
    n       INTEGER
            The number of columns of U12 and A22.

    @param[in]
    k       INTEGER
            The first row of U12 in the panel.

    @param[in]
    ib      INTEGER
            The number of rows of U12. A22 has the rows K+IB to M-1.

    @param[in,out]
    dA      HALF array on the GPU, dimension (LDDA,N).
            The columns of the panel that hold U12 and A22, from the first row
            of the panel.

    @param[in]
    ldda    INTEGER
            The leading dimension of the array dA.

    @param[in,out]
    state   The state for these columns. dsum and dstep are set by
            magma_hgetrf_dynscale_trsm_native.

    @param[in]
    queue   magma_queue_t
            Queue to execute in.
*******************************************************************************/
extern "C" void
magma_hgetrf_dynscale_panel_native(
    magma_int_t m, magma_int_t n, magma_int_t k, magma_int_t ib,
    magmaHalf_ptr dA, magma_int_t ldda,
    magma_hgetrf_dynscale_t state, magma_queue_t queue )
{
    if (n <= 0) return;
    const float growth = powf( 1.0f + HGETRF_U16, ib + 2 );
    hgetrf_dynscale_panel_kernel <<< n, PANEL_NTH, 0, queue->cuda_stream() >>>
        ( m, k, ib, dA, ldda, state, growth );
}


/******************************************************************************/
// dmax[c] = largest entry of column c of the m-by-n matrix A, if
//     dbound[c] + margin*dsum[c] > HGETRF_MAX_BLOCK
// for column c, or for another column in the same thread block: a cache line
// has entries of several columns, so their maxima cost no more. The maximum is
// taken on the bits of the FP32 numbers as integers, that have the same order for
// numbers >= 0 (NaN is the largest). dmax[c] is negative on entry.
__global__ void
hgetrf_dynscale_amax_kernel(
    int m, int n, const magmaHalf *dAT, int lddat,
    const float *dbound, const float *dsum, float margin, int *dmax )
{
    __shared__ int any;
    const int c = blockIdx.x*TRAIL_NTH + threadIdx.x;
    any = 0;
    __syncthreads();
    if (c < n && dbound[c] + margin*dsum[c] > HGETRF_MAX_BLOCK) any = 1;
    __syncthreads();
    if (any == 0 || c >= n) return;

    const int i = blockIdx.y*TRAIL_ROWS;
    const float amax = amax_thread( min( TRAIL_ROWS, m-i ), dAT + c + (size_t)i*lddat, lddat );
    atomicMax( &dmax[c], __float_as_int( amax ));
}

// Replaces the bounds by the new maxima.
__global__ void
hgetrf_dynscale_bound_kernel( int n, int *dmax, float *dbound )
{
    const int c = blockIdx.x*TRAIL_NTH + threadIdx.x;
    if (c >= n || dmax[c] < 0) return;
    dbound[c] = __int_as_float( dmax[c] );
    dmax[c]   = -1;
}

// Computes the bounds again where dbound[c] + margin*dsum[c] is too large.
static void
hgetrf_dynscale_amax(
    magma_int_t m, magma_int_t n,
    magmaHalf_const_ptr dAT, magma_int_t lddat,
    float *dbound, const float *dsum, float margin, int *dmax, magma_queue_t queue )
{
    dim3 threads( TRAIL_NTH, 1, 1 );
    dim3 grid( magma_ceildiv( n, TRAIL_NTH ), magma_ceildiv( m, TRAIL_ROWS ), 1 );
    dim3 grid1( magma_ceildiv( n, TRAIL_NTH ), 1, 1 );
    hgetrf_dynscale_amax_kernel <<< grid, threads, 0, queue->cuda_stream() >>>
        ( m, n, dAT, lddat, dbound, dsum, margin, dmax );
    hgetrf_dynscale_bound_kernel <<< grid1, threads, 0, queue->cuda_stream() >>>
        ( n, dmax, dbound );
}

/***************************************************************************//**
    Purpose
    -------
    Computes the bounds of the m-by-n trailing matrix A, stored transposed, from
    its largest entries, for the columns for which the next block step is
    expected to need it. Without this, the next triangular solve would have to do
    it, with one thread per column. The columns are chosen with dsum of the last
    block step, so this has no effect on the correctness.

    @param[in]
    m       INTEGER
            The number of rows of A.

    @param[in]
    n       INTEGER
            The number of columns of A.

    @param[in]
    dAT     HALF array on the GPU, dimension (LDDAT,M).
            A^T.

    @param[in]
    lddat   INTEGER
            The leading dimension of the array dAT.

    @param
    dwork   REAL array on the GPU, dimension (N).
            Workspace. All bits must be 1 on entry, and are 1 on exit.

    @param[in,out]
    state   The state for these columns. Only dbound is changed.

    @param[in]
    queue   magma_queue_t
            Queue to execute in.
*******************************************************************************/
extern "C" void
magma_hgetrf_dynscale_bounds_native(
    magma_int_t m, magma_int_t n,
    magmaHalf_const_ptr dAT, magma_int_t lddat,
    float *dwork,
    magma_hgetrf_dynscale_t state, magma_queue_t queue )
{
    if (m <= 0 || n <= 0) return;
    // the sums usually grow a little from one block step to the next
    const float margin = 1.25f;
    hgetrf_dynscale_amax( m, n, dAT, lddat, state.dbound, state.dsum, margin, (int*) dwork, queue );
}


/******************************************************************************/
// Sets the factors ds of the columns, and updates the bounds.
__global__ void
hgetrf_dynscale_test_kernel(
    int n, int ib, float *ds, float *dbound, const float *dsum, float growth )
{
    const int c = blockIdx.x*TRAIL_NTH + threadIdx.x;
    if (c >= n) return;
    float bound = dbound[c], sum = dsum[c], s = 1.0f;
    if (bound + sum > HGETRF_MAX_BLOCK && isfinite( bound + sum )) {
        s     = pow2_to_one( bound + sum );
        bound = bound*s + HGETRF_ETA_RANK1;
        sum   = sum*s + ib*HGETRF_ETA_RANK1;
    }
    ds[c]     = s;
    dbound[c] = growth*(bound + sum) + HGETRF_ETA_BLOCK;
}

/***************************************************************************//**
    Purpose
    -------
    The same as magma_hgetrf_dynscale_panel_native, for the trailing matrix,
    which is stored transposed.
    The tests and the scaling are separate kernels, since each thread block has a
    part of the rows of several columns.

    @param[in]
    m       INTEGER
            The number of rows of the full matrix.

    @param[in]
    n       INTEGER
            The number of columns of the trailing matrix.

    @param[in]
    k       INTEGER
            The first row of U12.

    @param[in]
    ib      INTEGER
            The number of rows of U12.

    @param[in,out]
    dAT     HALF array on the GPU, dimension (LDDAT,M).
            The transpose of the N trailing columns, from the first row of the
            full matrix.

    @param[in]
    lddat   INTEGER
            The leading dimension of the array dAT.

    @param
    dwork   REAL array on the GPU, dimension (2*N).
            Workspace. All bits of the first N entries must be 1 on entry, and
            are 1 on exit.

    @param[in,out]
    state   The state for these columns. dsum and dstep are set by
            magma_hgetrf_dynscale_trsm_native.

    @param[in]
    queue   magma_queue_t
            Queue to execute in.
*******************************************************************************/
extern "C" void
magma_hgetrf_dynscale_trailing_native(
    magma_int_t m, magma_int_t n, magma_int_t k, magma_int_t ib,
    magmaHalf_ptr dAT, magma_int_t lddat,
    float *dwork,
    magma_hgetrf_dynscale_t state, magma_queue_t queue )
{
    const magma_int_t next = k + ib;
    if (n <= 0) return;
    int   *dmax = (int*) dwork;
    float *ds   = dwork + n;
    const float growth = powf( 1.0f + HGETRF_U16, ib + 2 );

    // the factors of the triangular solve, for the rows outside of U12
    magma_hgetrf_scale_columns_native( k, n, dAT, lddat, state.dstep, state.dscale, state.dbound, queue );
    if (m <= next) return;
    magma_hgetrf_scale_columns_native( m-next, n, dAT + (size_t)next*lddat, lddat, state.dstep, NULL, NULL, queue );

    hgetrf_dynscale_amax( m-next, n, dAT + (size_t)next*lddat, lddat,
                          state.dbound, state.dsum, 1.0f, dmax, queue );

    dim3 threads( TRAIL_NTH, 1, 1 );
    dim3 grid( magma_ceildiv( n, TRAIL_NTH ), 1, 1 );
    hgetrf_dynscale_test_kernel <<< grid, threads, 0, queue->cuda_stream() >>>
        ( n, ib, ds, state.dbound, state.dsum, growth );
    magma_hgetrf_scale_columns_native( m, n, dAT, lddat, ds, state.dscale, NULL, queue );
}


/******************************************************************************/
// Each thread scales TRAIL_ROWS rows of one column of A.
__global__ void
hgetrf_scale_columns_kernel(
    int m, int n, magmaHalf *dAT, int lddat,
    const float *dfac, double *dscale, float *dbound )
{
    const int c = blockIdx.x*TRAIL_NTH + threadIdx.x;
    if (c >= n) return;
    const float s = dfac[c];
    if (s == 1.0f) return;
    const int i = blockIdx.y*TRAIL_ROWS;
    scal_thread( min( TRAIL_ROWS, m-i ), s, dAT + c + (size_t)i*lddat, lddat );
    if (i == 0 && dscale != NULL) dscale[c] *= s;
    if (i == 0 && dbound != NULL) dbound[c]  = dbound[c]*s + HGETRF_ETA_RANK1;
}

/***************************************************************************//**
    Purpose
    -------
    Multiplies column c of the m-by-n matrix A, stored transposed, and
    dscale[c] and dbound[c], by dfac[c], a power of two, for c = 0, ..., n-1.
    Columns with factor 1 are not accessed.

    @param[in]
    m       INTEGER
            The number of rows of A.  If M = 0, only dscale and dbound
            are changed.

    @param[in]
    n       INTEGER
            The number of columns of A.  N >= 0.

    @param[in,out]
    dAT     HALF array on the GPU, dimension (LDDAT,M).
            A^T.

    @param[in]
    lddat   INTEGER
            The leading dimension of the array dAT.

    @param[in]
    dfac    REAL array on the GPU, dimension (N).
            The factors.

    @param[in,out]
    dscale  DOUBLE PRECISION array on the GPU, dimension (N), or NULL.

    @param[in,out]
    dbound  REAL array on the GPU, dimension (N), or NULL.

    @param[in]
    queue   magma_queue_t
            Queue to execute in.
*******************************************************************************/
extern "C" void
magma_hgetrf_scale_columns_native(
    magma_int_t m, magma_int_t n,
    magmaHalf_ptr dAT, magma_int_t lddat,
    const float *dfac, double *dscale, float *dbound, magma_queue_t queue )
{
    if (n <= 0) return;

    dim3 threads( TRAIL_NTH, 1, 1 );
    dim3 grid( magma_ceildiv( n, TRAIL_NTH ), magma_ceildiv( max(m,1), TRAIL_ROWS ), 1 );
    hgetrf_scale_columns_kernel <<< grid, threads, 0, queue->cuda_stream() >>>
        ( m, n, dAT, lddat, dfac, dscale, dbound );
}

#endif // CUDA_VERSION >= 7500 || defined(MAGMA_HAVE_HIP)
