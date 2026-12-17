/*
    -- MAGMA (version 2.0) --
       Univ. of Tennessee, Knoxville
       Univ. of California, Berkeley
       Univ. of Colorado, Denver
       @date

       @author Nima Sahraneshinsamani (Universitat Jaume I)
       @author Sandra Catalan (Universitat Jaume I)
       @author Jose R. Herrero (Universitat Politecnica de Catalunya)

       The interface of magma_zgetrf_nopiv_expert_gpu_work follows
       magma_zgetrf_expert_gpu_work in zgetrf_gpu.cpp.

       @precisions normal z -> s d c
*/
#include "magma_internal.h"

#define PRECISION_z

// width of the diagonal tiles factored by magma_zgetf2_nopiv_native_fused
#if defined(PRECISION_s) || defined(PRECISION_d)
#define ZGETF2_NOPIV_NATIVE_NB 64
#else
#define ZGETF2_NOPIV_NATIVE_NB 32
#endif

/***************************************************************************//**
    Purpose
    -------
    ZGETF2_NOPIV_NATIVE computes the LU factorization without pivoting of an
    M-by-N matrix A on the GPU:
        A = L * U
    where L is lower triangular with unit diagonal elements (lower
    trapezoidal if m > n), and U is upper triangular (upper trapezoidal
    if m < n).

    The diagonal tiles are factored by magma_zgetf2_nopiv_native_fused,
    followed by triangular solves and an update of the rest of the matrix.
    All work is done on a single queue, and no host synchronization is
    performed. It is meant for panels, as in magma_zgetrf_nopiv_expert_gpu_work.

    Arguments
    ---------
    @param[in]
    m       INTEGER
            The number of rows of the matrix A.  M >= 0.

    @param[in]
    n       INTEGER
            The number of columns of the matrix A.  N >= 0.

    @param[in,out]
    dA      COMPLEX_16 array on the GPU, dimension (LDDA,N).
            On entry, the M-by-N matrix to be factored.
            On exit, the factors L and U from the factorization
            A = L*U; the unit diagonal elements of L are not stored.

    @param[in]
    ldda    INTEGER
            The leading dimension of the array dA.  LDDA >= max(1,M).

    @param[in,out]
    dinfo   INTEGER, stored on the GPU.
            If dinfo is zero on entry and U(k,k) is exactly zero, it is set to
            gbstep + k (one-based). A nonzero value on entry is not changed.

    @param[in]
    gbstep  INTEGER
            The offset of dA in the full matrix, used for dinfo.

    @param[in]
    queue   magma_queue_t
            Queue to execute in.

    @return
      -     = 0:  successful exit
      -     < 0:  if -i, the i-th argument had an illegal value,
                  or a kernel could not be launched.

    @ingroup magma_getf2_nopiv
*******************************************************************************/
extern "C" magma_int_t
magma_zgetf2_nopiv_native(
    magma_int_t m, magma_int_t n,
    magmaDoubleComplex_ptr dA, magma_int_t ldda,
    magma_int_t *dinfo, magma_int_t gbstep,
    magma_queue_t queue )
{
    #define dA(i_, j_) (dA + (i_) + (size_t)(j_)*ldda)

    const magmaDoubleComplex c_one     = MAGMA_Z_ONE;
    const magmaDoubleComplex c_neg_one = MAGMA_Z_NEG_ONE;
    const magma_int_t nb = ZGETF2_NOPIV_NATIVE_NB;

    magma_int_t arginfo = 0;
    if (m < 0) {
        arginfo = -1;
    } else if (n < 0) {
        arginfo = -2;
    } else if (ldda < max(1,m)) {
        arginfo = -4;
    }

    if (arginfo != 0) {
        magma_xerbla( __func__, -(arginfo) );
        return arginfo;
    }

    magma_int_t minmn = min(m, n);
    for (magma_int_t j = 0; j < minmn; j += nb) {
        magma_int_t ib   = min(nb, minmn-j);
        magma_int_t rows = m - j - ib;
        magma_int_t cols = n - j - ib;

        arginfo = magma_zgetf2_nopiv_native_fused( ib, ib, dA(j,j), ldda, dinfo, gbstep+j, queue );
        if (arginfo != 0) {
            return arginfo;
        }

        if (rows > 0) {
            magma_ztrsm( MagmaRight, MagmaUpper, MagmaNoTrans, MagmaNonUnit,
                         rows, ib,
                         c_one, dA(j,    j), ldda,
                                dA(j+ib, j), ldda, queue );
        }
        if (cols > 0) {
            magma_ztrsm( MagmaLeft, MagmaLower, MagmaNoTrans, MagmaUnit,
                         ib, cols,
                         c_one, dA(j, j   ), ldda,
                                dA(j, j+ib), ldda, queue );
        }
        if (rows > 0 && cols > 0) {
            magma_zgemm( MagmaNoTrans, MagmaNoTrans,
                         rows, cols, ib,
                         c_neg_one, dA(j+ib, j   ), ldda,
                                    dA(j,    j+ib), ldda,
                         c_one,     dA(j+ib, j+ib), ldda, queue );
        }
    }

    return 0;

    #undef dA
}


/***************************************************************************//**
    Purpose
    -------
    ZGETRF_NOPIV_EXPERT_GPU_WORK computes the LU factorization without
    pivoting of a general M-by-N matrix A, using the GPU only (native mode):
        A = L * U
    where L is lower triangular with unit diagonal elements (lower
    trapezoidal if m > n), and U is upper triangular (upper trapezoidal
    if m < n).

    This is the right-looking Level 3 BLAS version of the algorithm with a
    lookahead of one panel: the diagonal block, the block column of L, and
    the update of the next block column run on queues[0], while the block
    row of U and the update of the rest of the matrix run on queues[1].

    Without pivoting, the factorization is stable only for some classes of
    matrices (e.g., diagonally dominant), or after the rows have been
    reordered, for example with pivots computed in lower precision.

    This is an expert interface: the caller provides the GPU workspace,
    the queues, and the events.

    Arguments
    ---------
    @param[in]
    m       INTEGER
            The number of rows of the matrix A.  M >= 0.

    @param[in]
    n       INTEGER
            The number of columns of the matrix A.  N >= 0.

    @param[in,out]
    dA      COMPLEX_16 array on the GPU, dimension (LDDA,N).
            On entry, the M-by-N matrix to be factored.
            On exit, the factors L and U from the factorization
            A = L*U; the unit diagonal elements of L are not stored.

    @param[in]
    ldda    INTEGER
            The leading dimension of the array dA.  LDDA >= max(1,M).

    @param[out]
    info    INTEGER
      -     = 0:  successful exit
      -     < 0:  if INFO = -i, the i-th argument had an illegal value
                  or another error occured, such as a failed kernel launch.
      -     > 0:  if INFO = i, U(i,i) is exactly zero. The factorization
                  has been completed, but the factor U is exactly
                  singular, and division by zero will occur if it is used
                  to solve a system of equations.

    @param[in]
    nb      INTEGER
            The block size of the outer blocked algorithm.  NB >= 1.
            See magma_get_zgetrf_native_nb.

    @param[in]
    device_work  Workspace, allocated on device (GPU) memory.

    @param[in,out]
    lwork_device   INTEGER pointer
                   The size of the workspace (device_work) in bytes
                   - lwork_device[0] < 0: a workspace query is assumed, the routine
                     calculates the required amount of workspace and returns
                     it in lwork_device. The workspace itself is not referenced, and no
                     factorization is performed.
                   - lwork_device[0] >= 0: the routine assumes that the user has provided
                     a workspace with the size in lwork_device.

    @param[in]
    events  magma_event_t array of size two
            Created and destroyed by the caller.

    @param[in]
    queues  magma_queue_t array of size two
            Created and destroyed by the caller.
            On exit, both queues are synchronized.

    Further Details
    ---------------
    The native factorization without pivoting is used, after the rows are
    reordered with pivots computed in half precision, by the pre-pivoted LU
    described in:
    N. Sahraneshinsamani, S. Catalan, and J. R. Herrero, "Mixed-precision
    pre-pivoting strategy for the LU factorization," The Journal of
    Supercomputing, vol. 81, art. 87, 2025.
    https://doi.org/10.1007/s11227-024-06523-w

    @ingroup magma_getrf_nopiv
*******************************************************************************/
extern "C" magma_int_t
magma_zgetrf_nopiv_expert_gpu_work(
    magma_int_t m, magma_int_t n,
    magmaDoubleComplex_ptr dA, magma_int_t ldda,
    magma_int_t *info, magma_int_t nb,
    void* device_work, magma_int_t *lwork_device,
    magma_event_t events[2], magma_queue_t queues[2] )
{
    #define dA(i_, j_) (dA + (i_) + (size_t)(j_)*ldda)

    const magmaDoubleComplex c_one     = MAGMA_Z_ONE;
    const magmaDoubleComplex c_neg_one = MAGMA_Z_NEG_ONE;

    // workspace: only the device copy of info
    magma_int_t d_workspace_bytes = sizeof(magma_int_t);

    *info = 0;
    if (m < 0) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (ldda < max(1,m)) {
        *info = -4;
    } else if (nb < 1) {
        *info = -6;
    }

    if (*info != 0) {
        magma_xerbla( __func__, -(*info) );
        return *info;
    }

    // workspace query
    if ( *lwork_device < 0 ) {
        *lwork_device = d_workspace_bytes;
        return *info;
    }

    if ( *lwork_device < d_workspace_bytes ) {
        *info = -8;
        magma_xerbla( __func__, -(*info) );
        return *info;
    }

    // Quick return if possible
    if (m == 0 || n == 0) {
        return *info;
    }

    magma_int_t *dinfo = (magma_int_t*)device_work;
    magma_memset_async( dinfo, 0, sizeof(magma_int_t), queues[0] );

    // Data path. The matrix stays in GPU memory; only info is copied to the
    // host at the end. Step j, with ib = min(nb, minmn-j):
    //
    //            j     j+ib    j+ib+nb
    //          +------+-------+---------+
    //     j    | A11  | A12   | A12'    |   A11: magma_zgetf2_nopiv_native    queues[0]
    //          +------+-------+---------+   A21 := A21 * U11^{-1}  (ztrsm)     queues[0]
    //     j+ib | A21  | A22   | A22'    |   [A12 A12'] := L11^{-1} [A12 A12']  queues[1]
    //          |      | (near)| (far)   |   A22  -= A21 * A12      (zgemm)     queues[0]
    //          +------+-------+---------+   A22' -= A21 * A12'     (zgemm)     queues[1]
    //
    // queues[0] holds the critical path: the next diagonal block is in the
    // near block column, so it can be factored while queues[1] updates the
    // far part.
    // events[0]: A11 is factored (recorded on queues[0]),
    //            then the block row of U is solved (recorded on queues[1])
    // events[1]: A21 is solved (recorded on queues[0])
    magma_int_t minmn = min(m, n);
    for (magma_int_t j = 0; j < minmn; j += nb) {
        magma_int_t ib   = min(nb, minmn-j);
        magma_int_t rows = m - j - ib;
        magma_int_t cols = n - j - ib;

        // factor the diagonal block
        *info = magma_zgetf2_nopiv_native( ib, ib, dA(j,j), ldda, dinfo, j, queues[0] );
        if (*info != 0) {
            break;
        }
        magma_event_record( events[0], queues[0] );

        // solve for the block column of L
        if (rows > 0) {
            magma_ztrsm( MagmaRight, MagmaUpper, MagmaNoTrans, MagmaNonUnit,
                         rows, ib,
                         c_one, dA(j,    j), ldda,
                                dA(j+ib, j), ldda, queues[0] );
            magma_event_record( events[1], queues[0] );
        }

        // solve for the block row of U
        if (cols > 0) {
            magma_queue_wait_event( queues[1], events[0] );
            magma_ztrsm( MagmaLeft, MagmaLower, MagmaNoTrans, MagmaUnit,
                         ib, cols,
                         c_one, dA(j, j   ), ldda,
                                dA(j, j+ib), ldda, queues[1] );
            magma_event_record( events[0], queues[1] );
        }

        // update the next block column (lookahead) on queues[0],
        // and the rest of the trailing matrix on queues[1]
        if (rows > 0 && cols > 0) {
            magma_int_t near_cols = min(nb, minmn-j-ib);
            magma_queue_wait_event( queues[0], events[0] );
            magma_zgemm( MagmaNoTrans, MagmaNoTrans,
                         rows, near_cols, ib,
                         c_neg_one, dA(j+ib, j   ), ldda,
                                    dA(j,    j+ib), ldda,
                         c_one,     dA(j+ib, j+ib), ldda, queues[0] );
            if (cols > near_cols) {
                magma_queue_wait_event( queues[1], events[1] );
                magma_zgemm( MagmaNoTrans, MagmaNoTrans,
                             rows, cols-near_cols, ib,
                             c_neg_one, dA(j+ib, j              ), ldda,
                                        dA(j,    j+ib+near_cols), ldda,
                             c_one,     dA(j+ib, j+ib+near_cols), ldda, queues[1] );
            }
        }
    }

    if (*info == 0) {
        magma_igetvector_async( 1, dinfo, 1, info, 1, queues[0] );
    }
    magma_queue_sync( queues[0] );
    magma_queue_sync( queues[1] );

    return *info;

    #undef dA
}


/***************************************************************************//**
    Purpose
    -------
    ZGETRF_NOPIV_NATIVE computes the LU factorization without pivoting of a
    general M-by-N matrix A, using the GPU only (native mode):
        A = L * U
    where L is lower triangular with unit diagonal elements (lower
    trapezoidal if m > n), and U is upper triangular (upper trapezoidal
    if m < n).

    It allocates the workspace, the queues, and the events, and calls
    magma_zgetrf_nopiv_expert_gpu_work. Unlike magma_zgetrf_nopiv_gpu,
    the panels are factored on the GPU, not on the CPU.

    Arguments
    ---------
    @param[in]
    m       INTEGER
            The number of rows of the matrix A.  M >= 0.

    @param[in]
    n       INTEGER
            The number of columns of the matrix A.  N >= 0.

    @param[in,out]
    dA      COMPLEX_16 array on the GPU, dimension (LDDA,N).
            On entry, the M-by-N matrix to be factored.
            On exit, the factors L and U from the factorization
            A = L*U; the unit diagonal elements of L are not stored.

    @param[in]
    ldda    INTEGER
            The leading dimension of the array dA.  LDDA >= max(1,M).

    @param[out]
    info    INTEGER
      -     = 0:  successful exit
      -     < 0:  if INFO = -i, the i-th argument had an illegal value
                  or another error occured, such as memory allocation failed.
      -     > 0:  if INFO = i, U(i,i) is exactly zero. The factorization
                  has been completed, but the factor U is exactly
                  singular, and division by zero will occur if it is used
                  to solve a system of equations.

    @ingroup magma_getrf_nopiv
*******************************************************************************/
extern "C" magma_int_t
magma_zgetrf_nopiv_native(
    magma_int_t m, magma_int_t n,
    magmaDoubleComplex_ptr dA, magma_int_t ldda,
    magma_int_t *info )
{
    magma_int_t nb = magma_get_zgetrf_native_nb( m, n );
    void *device_work = NULL;
    magma_int_t lwork_device[1] = {-1};

    // query workspace and check arguments
    magma_zgetrf_nopiv_expert_gpu_work(
        m, n, NULL, ldda, info, nb,
        NULL, lwork_device, NULL, NULL );
    if (*info != 0) {
        return *info;
    }

    if (MAGMA_SUCCESS != magma_malloc( &device_work, lwork_device[0] )) {
        *info = MAGMA_ERR_DEVICE_ALLOC;
        return *info;
    }

    magma_device_t cdev;
    magma_queue_t queues[2];
    magma_event_t events[2];
    magma_getdevice( &cdev );
    magma_queue_create( cdev, &queues[0] );
    magma_queue_create( cdev, &queues[1] );
    magma_event_create_untimed( &events[0] );
    magma_event_create_untimed( &events[1] );

    magma_zgetrf_nopiv_expert_gpu_work(
        m, n, dA, ldda, info, nb,
        device_work, lwork_device, events, queues );

    magma_event_destroy( events[0] );
    magma_event_destroy( events[1] );
    magma_queue_destroy( queues[0] );
    magma_queue_destroy( queues[1] );
    magma_free( device_work );

    return *info;
}
