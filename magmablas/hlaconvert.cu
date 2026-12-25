/*
    -- MAGMA (version 2.0) --
       Univ. of Tennessee, Knoxville
       Univ. of California, Berkeley
       Univ. of Colorado, Denver
       @date

       @author Azzam Haidar
       @author Nima Sahraneshinsamani (Universitat Jaume I)
       @author Jose I. Aliaga (Universitat Jaume I)
       @author Sandra Catalan (Universitat Jaume I)
       @author Jose R. Herrero (Universitat Politecnica de Catalunya)

       Added to the original file: magmablas_dtranspose_dp2hp_scaled,
       magmablas_dtranspose_dp2hp_colscaled, and magmablas_htranspose_hp2dp_unscaled.

       @precisions magmaHalf
*/
#include <cuda.h>    // for CUDA_VERSION
#include "magma_internal.h"

#if CUDA_VERSION >= 7500 || defined(MAGMA_HAVE_HIP)

// To deal with really large matrices, this launchs multiple super blocks,
// each with up to 64K-1 x 64K-1 thread blocks, which is up to 4194240 x 4194240 matrix with BLK=64.
// CUDA architecture 2.0 limits each grid dimension to 64K-1.
// Instances arose for vectors used by sparse matrices with M > 4194240, though N is small.
const magma_int_t max_blocks = 65535;

// BLK_X and BLK_Y need to be equal for zlaset_q to deal with diag & offdiag
// when looping over super blocks.
// Formerly, BLK_X and BLK_Y could be different.
#define BLK_X 64
#define BLK_Y BLK_X

/******************************************************************************/
/*
    Divides matrix into ceil( m/BLK_X ) x ceil( n/BLK_Y ) blocks.
    Each block has BLK_X threads.
    Each thread loops across one row, updating BLK_Y entries.

    Code similar to zlaset, zlacpy, zlag2c, clag2z, zgeadd.
*/
static __device__
void convert_dp2hp_device(
    int m, int n,
    const double *dA, int ldda,
          magmaHalf *dB, int lddb )
{
    int ind = blockIdx.x*BLK_X + threadIdx.x;
    int iby = blockIdx.y*BLK_Y;
    /* check if full block-column */
    bool full = (iby + BLK_Y <= n);
    /* do only rows inside matrix */
    if ( ind < m ) {
        dA += ind + iby*ldda;
        dB += ind + iby*lddb;
        if ( full ) {
            // full block-column
            #pragma unroll
            for( int j=0; j < BLK_Y; ++j ) {
                dB[j*lddb] = __float2half( float(dA[j*ldda]) );
            }
        }
        else {
            // partial block-column
            for( int j=0; j < BLK_Y && iby+j < n; ++j ) {
                dB[j*lddb] = __float2half( float(dA[j*ldda]) );
            }
        }
    }
}
/******************************************************************************/
/*
    Divides matrix into ceil( m/BLK_X ) x ceil( n/BLK_Y ) blocks.
    Each block has BLK_X threads.
    Each thread loops across one row, updating BLK_Y entries.

    Code similar to zlaset, zlacpy, zlag2c, clag2z, zgeadd.
*/
static __device__
void convert_hp2dp_device(
    int m, int n,
    const magmaHalf *dA, int ldda,
          double *dB, int lddb )
{
    int ind = blockIdx.x*BLK_X + threadIdx.x;
    int iby = blockIdx.y*BLK_Y;
    /* check if full block-column */
    bool full = (iby + BLK_Y <= n);
    /* do only rows inside matrix */
    if ( ind < m ) {
        dA += ind + iby*ldda;
        dB += ind + iby*lddb;
        if ( full ) {
            // full block-column
            #pragma unroll
            for( int j=0; j < BLK_Y; ++j ) {
                dB[j*lddb] = double(__half2float( dA[j*ldda] ));
            }
        }
        else {
            // partial block-column
            for( int j=0; j < BLK_Y && iby+j < n; ++j ) {
                dB[j*lddb] = double(__half2float( dA[j*ldda] ));
            }
        }
    }
}
/******************************************************************************/
/*
    Divides matrix into ceil( m/BLK_X ) x ceil( n/BLK_Y ) blocks.
    Each block has BLK_X threads.
    Each thread loops across one row, updating BLK_Y entries.

    Code similar to zlaset, zlacpy, zlag2c, clag2z, zgeadd.
*/
static __device__
void convert_sp2hp_device(
    int m, int n,
    const float  *dA, int ldda,
          magmaHalf *dB, int lddb )
{
    int ind = blockIdx.x*BLK_X + threadIdx.x;
    int iby = blockIdx.y*BLK_Y;
    /* check if full block-column */
    bool full = (iby + BLK_Y <= n);
    /* do only rows inside matrix */
    if ( ind < m ) {
        dA += ind + iby*ldda;
        dB += ind + iby*lddb;
        if ( full ) {
            // full block-column
            #pragma unroll
            for( int j=0; j < BLK_Y; ++j ) {
                dB[j*lddb] = __float2half( dA[j*ldda] );
            }
        }
        else {
            // partial block-column
            for( int j=0; j < BLK_Y && iby+j < n; ++j ) {
                dB[j*lddb] = __float2half( dA[j*ldda] );
            }
        }
    }
}
/******************************************************************************/
/*
    Divides matrix into ceil( m/BLK_X ) x ceil( n/BLK_Y ) blocks.
    Each block has BLK_X threads.
    Each thread loops across one row, updating BLK_Y entries.

    Code similar to zlaset, zlacpy, zlag2c, clag2z, zgeadd.
*/
static __device__
void convert_hp2sp_device(
    int m, int n,
    const magmaHalf *dA, int ldda,
          float  *dB, int lddb )
{
    int ind = blockIdx.x*BLK_X + threadIdx.x;
    int iby = blockIdx.y*BLK_Y;
    /* check if full block-column */
    bool full = (iby + BLK_Y <= n);
    /* do only rows inside matrix */
    if ( ind < m ) {
        dA += ind + iby*ldda;
        dB += ind + iby*lddb;
        if ( full ) {
            // full block-column
            #pragma unroll
            for( int j=0; j < BLK_Y; ++j ) {
                dB[j*lddb] = __half2float( dA[j*ldda] );
            }
        }
        else {
            // partial block-column
            for( int j=0; j < BLK_Y && iby+j < n; ++j ) {
                dB[j*lddb] = __half2float( dA[j*ldda] );
            }
        }
    }
}

/******************************************************************************/
/*
    kernel wrappers to call the device functions.
*/
__global__
void convert_dp2hp_kernel(
    int m, int n,
    const double *dA, int ldda,
          magmaHalf *dB, int lddb )
{
    convert_dp2hp_device(m, n, dA, ldda, dB, lddb);
}
/******************************************************************************/
/*
    kernel wrappers to call the device functions.
*/
__global__
void convert_hp2dp_kernel(
    int m, int n,
    const magmaHalf *dA, int ldda,
          double *dB, int lddb )
{
    convert_hp2dp_device(m, n, dA, ldda, dB, lddb);
}

/******************************************************************************/
/*
    kernel wrappers to call the device functions.
*/
__global__
void convert_sp2hp_kernel(
    int m, int n,
    const float  *dA, int ldda,
          magmaHalf *dB, int lddb )
{
    convert_sp2hp_device(m, n, dA, ldda, dB, lddb);
}
/******************************************************************************/
/*
    kernel wrappers to call the device functions.
*/
__global__
void convert_hp2sp_kernel(
    int m, int n,
    const magmaHalf *dA, int ldda,
          float  *dB, int lddb )
{
    convert_hp2sp_device(m, n, dA, ldda, dB, lddb);
}

/***************************************************************************//**
    Purpose
    -------
    HLACONVERT convert all or part of a two-dimensional matrix dA to another
    matrix dB.
    
    Arguments
    ---------
    
    @param[in]
    m       INTEGER
            The number of rows of the matrix dA.  M >= 0.
    
    @param[in]
    n       INTEGER
            The number of columns of the matrix dA.  N >= 0.
    
    @param[in]
    dA      COMPLEX_16 array, dimension (LDDA,N)
            The M-by-N matrix dA.
            If UPLO = MagmaUpper, only the upper triangle or trapezoid is accessed;
            if UPLO = MagmaLower, only the lower triangle or trapezoid is accessed.
    
    @param[in]
    ldda    INTEGER
            The leading dimension of the array dA.  LDDA >= max(1,M).
    
    @param[out]
    dB      COMPLEX_16 array, dimension (LDDB,N)
            The M-by-N matrix dB.
            On exit, dB = dA in the locations specified by UPLO.
    
    @param[in]
    lddb    INTEGER
            The leading dimension of the array dB.  LDDB >= max(1,M).
    
    @param[in]
    queue   magma_queue_t
            Queue to execute in.

    @ingroup magma_laconvert
*******************************************************************************/
extern "C" void
magmablas_convert_sp2hp(
    magma_int_t m, magma_int_t n,
    const float *dA, magma_int_t ldda,
         magmaHalf *dB, magma_int_t lddb,
    magma_queue_t queue )
{
    #define dA(i_, j_) (dA + (i_) + (j_)*ldda)
    #define dB(i_, j_) (dB + (i_) + (j_)*lddb)
    
    magma_int_t info = 0;
    if ( m < 0 )
        info = -1;
    else if ( n < 0 )
        info = -2;
    else if ( ldda < max(1,m))
        info = -4;
    else if ( lddb < max(1,m))
        info = -6;
    
    if ( info != 0 ) {
        magma_xerbla( __func__, -(info) );
        return;  //info;
    }
    
    if ( m == 0 || n == 0 ) {
        return;
    }
    
    assert( BLK_X == BLK_Y );
    const magma_int_t super_NB = max_blocks*BLK_X;
    dim3 super_grid( magma_ceildiv( m, super_NB ), magma_ceildiv( n, super_NB ) );
    
    dim3 threads( BLK_X, 1 );
    dim3 grid;
    
    magma_int_t mm, nn;
    for( unsigned int i=0; i < super_grid.x; ++i ) {
        mm = min(super_NB, m - magma_int_t(i)*super_NB);
        grid.x = magma_ceildiv( mm, BLK_X );
        for( unsigned int j=0; j < super_grid.y; ++j ) {  // full row
            nn = min(super_NB, n - magma_int_t(j)*super_NB);
            grid.y = magma_ceildiv( nn, BLK_Y );
            convert_sp2hp_kernel <<< grid, threads, 0, queue->cuda_stream() >>>
                ( mm, nn, dA(i*super_NB, j*super_NB), ldda, dB(i*super_NB, j*super_NB), lddb );
        }
    }
}
/***************************************************************************/
extern "C" void
magmablas_convert_hp2sp(
    magma_int_t m, magma_int_t n,
    const magmaHalf *dA, magma_int_t ldda,
          float  *dB, magma_int_t lddb,
    magma_queue_t queue )
{
    #define dA(i_, j_) (dA + (i_) + (j_)*ldda)
    #define dB(i_, j_) (dB + (i_) + (j_)*lddb)
    
    magma_int_t info = 0;
    if ( m < 0 )
        info = -1;
    else if ( n < 0 )
        info = -2;
    else if ( ldda < max(1,m))
        info = -4;
    else if ( lddb < max(1,m))
        info = -6;
    
    if ( info != 0 ) {
        magma_xerbla( __func__, -(info) );
        return;  //info;
    }
    
    if ( m == 0 || n == 0 ) {
        return;
    }
    
    assert( BLK_X == BLK_Y );
    const magma_int_t super_NB = max_blocks*BLK_X;
    dim3 super_grid( magma_ceildiv( m, super_NB ), magma_ceildiv( n, super_NB ) );
    
    dim3 threads( BLK_X, 1 );
    dim3 grid;
    
    magma_int_t mm, nn;
    for( unsigned int i=0; i < super_grid.x; ++i ) {
        mm = min(super_NB, m - magma_int_t(i)*super_NB);
        grid.x = magma_ceildiv( mm, BLK_X );
        for( unsigned int j=0; j < super_grid.y; ++j ) {  // full row
            nn = min(super_NB, n - magma_int_t(j)*super_NB);
            grid.y = magma_ceildiv( nn, BLK_Y );
            convert_hp2sp_kernel <<< grid, threads, 0, queue->cuda_stream() >>>
                ( mm, nn, dA(i*super_NB, j*super_NB), ldda, dB(i*super_NB, j*super_NB), lddb );
        }
    }

}
/***************************************************************************/
extern "C" void
magmablas_convert_dp2hp(
    magma_int_t m, magma_int_t n,
    const double *dA, magma_int_t ldda,
          magmaHalf *dB, magma_int_t lddb,
    magma_queue_t queue )
{
    #define dA(i_, j_) (dA + (i_) + (j_)*ldda)
    #define dB(i_, j_) (dB + (i_) + (j_)*lddb)
    
    magma_int_t info = 0;
    if ( m < 0 )
        info = -1;
    else if ( n < 0 )
        info = -2;
    else if ( ldda < max(1,m))
        info = -4;
    else if ( lddb < max(1,m))
        info = -6;
    
    if ( info != 0 ) {
        magma_xerbla( __func__, -(info) );
        return;  //info;
    }
    
    if ( m == 0 || n == 0 ) {
        return;
    }
    
    assert( BLK_X == BLK_Y );
    const magma_int_t super_NB = max_blocks*BLK_X;
    dim3 super_grid( magma_ceildiv( m, super_NB ), magma_ceildiv( n, super_NB ) );
    
    dim3 threads( BLK_X, 1 );
    dim3 grid;
    
    magma_int_t mm, nn;
    for( unsigned int i=0; i < super_grid.x; ++i ) {
        mm = min(super_NB, m - magma_int_t(i)*super_NB);
        grid.x = magma_ceildiv( mm, BLK_X );
        for( unsigned int j=0; j < super_grid.y; ++j ) {  // full row
            nn = min(super_NB, n - magma_int_t(j)*super_NB);
            grid.y = magma_ceildiv( nn, BLK_Y );
            convert_dp2hp_kernel <<< grid, threads, 0, queue->cuda_stream() >>>
                ( mm, nn, dA(i*super_NB, j*super_NB), ldda, dB(i*super_NB, j*super_NB), lddb );
        }
    }
}
/***************************************************************************/

extern "C" void
magmablas_convert_hp2dp(
    magma_int_t m, magma_int_t n,
    const magmaHalf *dA, magma_int_t ldda,
          double *dB, magma_int_t lddb,
    magma_queue_t queue )
{
    #define dA(i_, j_) (dA + (i_) + (j_)*ldda)
    #define dB(i_, j_) (dB + (i_) + (j_)*lddb)
    
    magma_int_t info = 0;
    if ( m < 0 )
        info = -1;
    else if ( n < 0 )
        info = -2;
    else if ( ldda < max(1,m))
        info = -4;
    else if ( lddb < max(1,m))
        info = -6;
    
    if ( info != 0 ) {
        magma_xerbla( __func__, -(info) );
        return;  //info;
    }
    
    if ( m == 0 || n == 0 ) {
        return;
    }
    
    assert( BLK_X == BLK_Y );
    const magma_int_t super_NB = max_blocks*BLK_X;
    dim3 super_grid( magma_ceildiv( m, super_NB ), magma_ceildiv( n, super_NB ) );
    
    dim3 threads( BLK_X, 1 );
    dim3 grid;
    
    magma_int_t mm, nn;
    for( unsigned int i=0; i < super_grid.x; ++i ) {
        mm = min(super_NB, m - magma_int_t(i)*super_NB);
        grid.x = magma_ceildiv( mm, BLK_X );
        for( unsigned int j=0; j < super_grid.y; ++j ) {  // full row
            nn = min(super_NB, n - magma_int_t(j)*super_NB);
            grid.y = magma_ceildiv( nn, BLK_Y );
            convert_hp2dp_kernel <<< grid, threads, 0, queue->cuda_stream() >>>
                ( mm, nn, dA(i*super_NB, j*super_NB), ldda, dB(i*super_NB, j*super_NB), lddb );
        }
    }

}

/******************************************************************************/
// Scaled transposes. Data path of every transpose kernel below: a
// TRANS_DP2HP_TILE x TRANS_DP2HP_TILE tile is read from global memory along
// the columns of A (coalesced), converted, stored in shared memory (one
// padding column avoids bank conflicts), and written to global memory along
// the columns of B (coalesced). The scaling factors are computed first, in a
// separate kernel, and read from global memory.
#define TRANS_DP2HP_TILE 32
#define TRANS_DP2HP_ROWS 8

// Power of two s such that max * s is in [0.5, 1), where max is given as the
// bit pattern of a non-negative double. Returns 1 if max is zero, inf or nan.
static __device__ double
pow2_scale_of( double max )
{
    if (!(max > 0.0) || !(max < INFINITY)) {
        return 1.0;
    }
    int e;
    frexp( max, &e );
    // for a subnormal max, max * s cannot reach [0.5, 1) within the double
    // range; use the largest power of two instead of overflowing to inf
    return ldexp( 1.0, min( -e, 1023 ));
}

static __device__ double
pow2_scale( unsigned long long bits )
{
    return pow2_scale_of( __longlong_as_double( (long long) bits ));
}

// B = (A*S)^T: the tile is read along the columns of A and written along
// the columns of B through shared memory. Row x of A (column x of B) is
// scaled by pow2_scale( colmax[x] ). The scaling is exact in double, then
// the value is rounded to float and to half.
__global__ void
dtranspose_dp2hp_scaled_kernel(
    int m, int n,
    const double * __restrict__ dA, int ldda,
    magmaHalf * __restrict__ dB, int lddb,
    const unsigned long long * __restrict__ colmax )
{
    __shared__ magmaHalf tile[TRANS_DP2HP_TILE][TRANS_DP2HP_TILE + 1];

    int x = blockIdx.x * TRANS_DP2HP_TILE + threadIdx.x;
    int y = blockIdx.y * TRANS_DP2HP_TILE + threadIdx.y;

    if (x < m) {
        const double s = pow2_scale( colmax[x] );
        #pragma unroll
        for (int k = 0; k < TRANS_DP2HP_TILE; k += TRANS_DP2HP_ROWS) {
            if (y + k < n) {
                tile[threadIdx.y + k][threadIdx.x] = (magmaHalf)(float)( dA[x + (size_t)(y + k) * ldda] * s );
            }
        }
    }
    __syncthreads();

    int bx = blockIdx.y * TRANS_DP2HP_TILE + threadIdx.x;
    int by = blockIdx.x * TRANS_DP2HP_TILE + threadIdx.y;

    if (bx < n) {
        #pragma unroll
        for (int k = 0; k < TRANS_DP2HP_TILE; k += TRANS_DP2HP_ROWS) {
            int col = by + k;
            if (col < m) {
                dB[bx + (size_t)col * lddb] = tile[threadIdx.x][threadIdx.y + k];
            }
        }
    }
}

// Largest |a| of every row of A (column of the transposed FP16 panel).
// Values are >= 0, so the bit pattern of a double orders like the value, and
// atomicMax on the bit pattern gives the maximum. Each thread walks along one
// row of a COLMAX_ROWS-wide block of columns; neighbouring threads read
// neighbouring rows of the same column, so the reads are coalesced.
// NaN is ignored by fmax, so a row with NaN is scaled by its other values.
#define COLMAX_ROWS 256

__global__ void
colmax_kernel(
    int m, int n, const double * __restrict__ dA, int ldda,
    unsigned long long * colmax )
{
    __shared__ double red[TRANS_DP2HP_ROWS][TRANS_DP2HP_TILE];

    const int x  = blockIdx.x * TRANS_DP2HP_TILE + threadIdx.x;
    const int y0 = blockIdx.y * COLMAX_ROWS;
    const int y1 = min( n, y0 + COLMAX_ROWS );

    double max = 0.0;
    if (x < m) {
        for (int y = y0 + threadIdx.y; y < y1; y += TRANS_DP2HP_ROWS) {
            max = fmax( max, fabs( dA[x + (size_t)y * ldda] ));
        }
    }
    red[threadIdx.y][threadIdx.x] = max;
    __syncthreads();

    if (threadIdx.y == 0 && x < m) {
        for (int k = 1; k < TRANS_DP2HP_ROWS; ++k) {
            max = fmax( max, red[k][threadIdx.x] );
        }
        atomicMax( colmax + x, (unsigned long long) __double_as_longlong( max ));
    }
}

/***************************************************************************//**
    Purpose
    -------
    magmablas_dtranspose_dp2hp_scaled transposes the m-by-n FP64 matrix A
    into the n-by-m FP16 matrix B, B = (A*S)^T, where S = diag(s_1, ..., s_m)
    scales each of the m columns of B (rows of A) by a power of two, such that
    the largest absolute value of each scaled column is in [0.5, 1).
    It is used for the panels of magma_dgetrf_mpf_native: the scaling keeps
    the values inside the FP16 range, and the scaling of columns does not
    change the pivots chosen by partial pivoting in exact arithmetic.

    The scaling is exact in FP64; the values are then rounded to FP32 and
    to FP16. A column of zeros, or with Inf or NaN, is not scaled.
    The scaling factors are not returned.

    Arguments
    ---------
    @param[in]
    m       INTEGER
            The number of rows of the matrix A, and columns of B.  M >= 0.

    @param[in]
    n       INTEGER
            The number of columns of the matrix A, and rows of B.  N >= 0.

    @param[in]
    dA      DOUBLE PRECISION array, dimension (LDDA,N), on the GPU.
            The m-by-n matrix A.

    @param[in]
    ldda    INTEGER
            The leading dimension of the array dA.  LDDA >= max(1,M).

    @param[out]
    dB      HALF array, dimension (LDDB,M), on the GPU.
            The n-by-m matrix B = (A*S)^T.

    @param[in]
    lddb    INTEGER
            The leading dimension of the array dB.  LDDB >= max(1,N).

    @param
    dwork   DOUBLE PRECISION array on the GPU, dimension (M).
            Workspace.

    @param[in]
    queue   magma_queue_t
            Queue to execute in.

    @ingroup magma_laconvert
*******************************************************************************/
extern "C" void
magmablas_dtranspose_dp2hp_scaled(
    magma_int_t m, magma_int_t n,
    const double *dA, magma_int_t ldda, magmaHalf *dB, magma_int_t lddb,
    double *dwork, magma_queue_t queue )
{
    magma_int_t info = 0;
    if ( m < 0 )
        info = -1;
    else if ( n < 0 )
        info = -2;
    else if ( ldda < max(1, m) )
        info = -4;
    else if ( lddb < max(1, n) )
        info = -6;

    if ( info != 0 ) {
        magma_xerbla( __func__, -(info) );
        return;
    }

    if ( m == 0 || n == 0 ) {
        return;
    }

    // largest |a| of each row of A, as the bit pattern of a double
    unsigned long long *colmax = (unsigned long long*) dwork;
    magma_memset_async( dwork, 0, m * sizeof(double), queue );

    dim3 threads( TRANS_DP2HP_TILE, TRANS_DP2HP_ROWS, 1 );
    dim3 grid( magma_ceildiv( m, TRANS_DP2HP_TILE ), magma_ceildiv( n, COLMAX_ROWS ), 1 );
    colmax_kernel <<< grid, threads, 0, queue->cuda_stream() >>> ( m, n, dA, ldda, colmax );

    grid.y = magma_ceildiv( n, TRANS_DP2HP_TILE );
    dtranspose_dp2hp_scaled_kernel <<< grid, threads, 0, queue->cuda_stream() >>>
        ( m, n, dA, ldda, dB, lddb, colmax );
}


/******************************************************************************/
// dscale[j] = power of two s such that max_i |A(i,j)| * s is in [0.5, 1).
// One thread block per column; NaN is ignored by fmax.
#define COLSCALE_NTH 256

__global__ void
colscale_kernel(
    int m, int n, const double * __restrict__ dA, int ldda,
    double * __restrict__ dscale )
{
    __shared__ double red[COLSCALE_NTH];
    const int j = blockIdx.x;
    const double *dAj = dA + (size_t)j * ldda;

    double max = 0.0;
    for (int i = threadIdx.x; i < m; i += COLSCALE_NTH) {
        max = fmax( max, fabs( dAj[i] ));
    }
    red[threadIdx.x] = max;
    __syncthreads();

    for (int k = COLSCALE_NTH/2; k > 0; k >>= 1) {
        if (threadIdx.x < k) {
            red[threadIdx.x] = fmax( red[threadIdx.x], red[threadIdx.x + k] );
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        dscale[j] = pow2_scale_of( red[0] );
    }
}

// B = (A*D)^T, where D = diag(dscale). Same tiling as
// dtranspose_dp2hp_scaled_kernel; column y of A is scaled by dscale[y].
__global__ void
dtranspose_dp2hp_colscaled_kernel(
    int m, int n,
    const double * __restrict__ dA, int ldda,
    magmaHalf * __restrict__ dB, int lddb,
    const double * __restrict__ dscale )
{
    __shared__ magmaHalf tile[TRANS_DP2HP_TILE][TRANS_DP2HP_TILE + 1];

    int x = blockIdx.x * TRANS_DP2HP_TILE + threadIdx.x;
    int y = blockIdx.y * TRANS_DP2HP_TILE + threadIdx.y;

    if (x < m) {
        #pragma unroll
        for (int k = 0; k < TRANS_DP2HP_TILE; k += TRANS_DP2HP_ROWS) {
            if (y + k < n) {
                tile[threadIdx.y + k][threadIdx.x] =
                    (magmaHalf)(float)( dA[x + (size_t)(y + k) * ldda] * dscale[y + k] );
            }
        }
    }
    __syncthreads();

    int bx = blockIdx.y * TRANS_DP2HP_TILE + threadIdx.x;
    int by = blockIdx.x * TRANS_DP2HP_TILE + threadIdx.y;

    if (bx < n) {
        #pragma unroll
        for (int k = 0; k < TRANS_DP2HP_TILE; k += TRANS_DP2HP_ROWS) {
            int col = by + k;
            if (col < m) {
                dB[bx + (size_t)col * lddb] = tile[threadIdx.x][threadIdx.y + k];
            }
        }
    }
}

// B = A^T, converted to double; the upper triangle of B (i <= j)
// is divided by dscale[j], which is a power of two, so exactly.
// *dnonfinite is set to max( m-j ) over the columns j of B with Inf or NaN; the
// maximum needs no other initial value than 0.
__global__ void
htranspose_hp2dp_unscaled_kernel(
    int m, int n,
    const magmaHalf * __restrict__ dA, int ldda,
    double * __restrict__ dB, int lddb,
    const double * __restrict__ dscale, int *dnonfinite )
{
    __shared__ magmaHalf tile[TRANS_DP2HP_TILE][TRANS_DP2HP_TILE + 1];

    int x = blockIdx.x * TRANS_DP2HP_TILE + threadIdx.x;
    int y = blockIdx.y * TRANS_DP2HP_TILE + threadIdx.y;

    if (x < m) {
        #pragma unroll
        for (int k = 0; k < TRANS_DP2HP_TILE; k += TRANS_DP2HP_ROWS) {
            if (y + k < n) {
                tile[threadIdx.y + k][threadIdx.x] = dA[x + (size_t)(y + k) * ldda];
            }
        }
    }
    __syncthreads();

    int bx = blockIdx.y * TRANS_DP2HP_TILE + threadIdx.x;
    int by = blockIdx.x * TRANS_DP2HP_TILE + threadIdx.y;

    if (bx < n) {
        int nonfinite = 0;
        #pragma unroll
        for (int k = 0; k < TRANS_DP2HP_TILE; k += TRANS_DP2HP_ROWS) {
            int col = by + k;
            if (col < m) {
                const float a = (float) tile[threadIdx.x][threadIdx.y + k];
                if (! isfinite( a )) {
                    nonfinite = max( nonfinite, m - col );
                }
                double b = (double) a;
                if (bx <= col) {
                    b /= dscale[col];
                }
                dB[bx + (size_t)col * lddb] = b;
            }
        }
        if (nonfinite > 0) {
            atomicMax( dnonfinite, nonfinite );
        }
    }
}


/***************************************************************************//**
    Purpose
    -------
    magmablas_dtranspose_dp2hp_colscaled transposes the m-by-n FP64 matrix A
    into the n-by-m FP16 matrix B, B = (A*D)^T, where D = diag(d_1, ..., d_n)
    scales each column of A by a power of two, such that the largest absolute
    value of each scaled column is in [0.5, 1). The scaling factors are
    returned in dscale, for magmablas_htranspose_hp2dp_unscaled.
    It is used by magma_dhgetrf_native: the scaling keeps the values inside
    the FP16 range, and the scaling of columns does not change the pivots
    chosen by partial pivoting in exact arithmetic.

    The scaling is exact in FP64; the values are then rounded to FP32 and
    to FP16. A column of zeros, or with Inf, is not scaled (d_j = 1).

    Arguments
    ---------
    @param[in]
    m       INTEGER
            The number of rows of the matrix A, and columns of B.  M >= 0.

    @param[in]
    n       INTEGER
            The number of columns of the matrix A, and rows of B.  N >= 0.

    @param[in]
    dA      DOUBLE PRECISION array, dimension (LDDA,N), on the GPU.
            The m-by-n matrix A.

    @param[in]
    ldda    INTEGER
            The leading dimension of the array dA.  LDDA >= max(1,M).

    @param[out]
    dB      HALF array, dimension (LDDB,M), on the GPU.
            The n-by-m matrix B = (A*D)^T.

    @param[in]
    lddb    INTEGER
            The leading dimension of the array dB.  LDDB >= max(1,N).

    @param[out]
    dscale  DOUBLE PRECISION array on the GPU, dimension (N).
            The scaling factors d_1, ..., d_n.

    @param[in]
    queue   magma_queue_t
            Queue to execute in.

    @ingroup magma_laconvert
*******************************************************************************/
extern "C" void
magmablas_dtranspose_dp2hp_colscaled(
    magma_int_t m, magma_int_t n,
    const double *dA, magma_int_t ldda, magmaHalf *dB, magma_int_t lddb,
    double *dscale, magma_queue_t queue )
{
    magma_int_t info = 0;
    if ( m < 0 )
        info = -1;
    else if ( n < 0 )
        info = -2;
    else if ( ldda < max(1, m) )
        info = -4;
    else if ( lddb < max(1, n) )
        info = -6;

    if ( info != 0 ) {
        magma_xerbla( __func__, -(info) );
        return;
    }

    if ( m == 0 || n == 0 ) {
        return;
    }

    colscale_kernel <<< n, COLSCALE_NTH, 0, queue->cuda_stream() >>>
        ( m, n, dA, ldda, dscale );

    dim3 threads( TRANS_DP2HP_TILE, TRANS_DP2HP_ROWS, 1 );
    dim3 grid( magma_ceildiv( m, TRANS_DP2HP_TILE ), magma_ceildiv( n, TRANS_DP2HP_TILE ), 1 );
    dtranspose_dp2hp_colscaled_kernel <<< grid, threads, 0, queue->cuda_stream() >>>
        ( m, n, dA, ldda, dB, lddb, dscale );
}


/***************************************************************************//**
    Purpose
    -------
    magmablas_htranspose_hp2dp_unscaled transposes the m-by-n FP16 matrix A
    into the n-by-m FP64 matrix B, B = A^T, and divides the upper triangle
    of B, B(i,j) with i <= j, by dscale(j). It undoes the column scaling of
    magmablas_dtranspose_dp2hp_colscaled on the U factor of an LU
    factorization: if (A*D) = P*L*U, then A = P*L*(U*D^{-1}).
    It also reports whether A has Inf or NaN.

    Arguments
    ---------
    @param[in]
    m       INTEGER
            The number of rows of the matrix A, and columns of B.  M >= 0.

    @param[in]
    n       INTEGER
            The number of columns of the matrix A, and rows of B.  N >= 0.

    @param[in]
    dA      HALF array, dimension (LDDA,N), on the GPU.
            The m-by-n matrix A.

    @param[in]
    ldda    INTEGER
            The leading dimension of the array dA.  LDDA >= max(1,M).

    @param[out]
    dB      DOUBLE PRECISION array, dimension (LDDB,M), on the GPU.
            The n-by-m matrix B.

    @param[in]
    lddb    INTEGER
            The leading dimension of the array dB.  LDDB >= max(1,N).

    @param[in]
    dscale  DOUBLE PRECISION array on the GPU, dimension (M).
            The scaling factors, powers of two, from
            magmablas_dtranspose_dp2hp_colscaled.

    @param[in,out]
    dnonfinite  INTEGER, stored on the GPU.
            On entry, 0. On exit, 0 if all entries of A are finite; otherwise
            M - j + 1, where j is the first column of B (1 <= j <= M) that has
            Inf or NaN.

    @param[in]
    queue   magma_queue_t
            Queue to execute in.

    @ingroup magma_laconvert
*******************************************************************************/
extern "C" void
magmablas_htranspose_hp2dp_unscaled(
    magma_int_t m, magma_int_t n,
    const magmaHalf *dA, magma_int_t ldda, double *dB, magma_int_t lddb,
    const double *dscale, magma_int_t *dnonfinite, magma_queue_t queue )
{
    magma_int_t info = 0;
    if ( m < 0 )
        info = -1;
    else if ( n < 0 )
        info = -2;
    else if ( ldda < max(1, m) )
        info = -4;
    else if ( lddb < max(1, n) )
        info = -6;

    if ( info != 0 ) {
        magma_xerbla( __func__, -(info) );
        return;
    }

    if ( m == 0 || n == 0 ) {
        return;
    }

    dim3 threads( TRANS_DP2HP_TILE, TRANS_DP2HP_ROWS, 1 );
    dim3 grid( magma_ceildiv( m, TRANS_DP2HP_TILE ), magma_ceildiv( n, TRANS_DP2HP_TILE ), 1 );
    htranspose_hp2dp_unscaled_kernel <<< grid, threads, 0, queue->cuda_stream() >>>
        ( m, n, dA, ldda, dB, lddb, dscale, (int*) dnonfinite );
}

#endif
