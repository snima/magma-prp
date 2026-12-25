/*
    -- MAGMA (version 2.0) --
       Univ. of Tennessee, Knoxville
       Univ. of California, Berkeley
       Univ. of Colorado, Denver
       @date

       @author Azzam Haidar
       @author Tingxing Dong
       @author Nima Sahraneshinsamani (Universitat Jaume I)
       @author Sandra Catalan (Universitat Jaume I)
       @author Jose R. Herrero (Universitat Politecnica de Catalunya)

       FP16 version of the recursive native panel in zgetrf_panel_native.cpp.
*/
#include "magma_internal.h"
#include "hgetrf_dynscale.h"

#define dA(i_, j_)  (dA + (i_) + (size_t)(j_)*ldda)

/******************************************************************************/
// Recursive LU of an m-by-n FP16 panel, m >= n. Panels of at most recnb
// columns are factored by the fused kernel; for wider panels, the left half
// is factored, the right half is updated (row swaps, trsm, gemm), and then
// factored recursively. All work is ordered on queue.
//
//   +-----+-----+   1. factor [A11; A21] (recursion, or fused kernel)
//   | A11 | A12 |   2. swap rows of [A12; A22]  (magma_hlaswp_rowparallel_native)
//   +-----+-----+   3. A12 = L11^{-1} A12        (magmablas_htrsm_work)
//   | A21 | A22 |   4. A22 = A22 - A21 * A12     (magma_hgemm)
//   |     |     |   5. factor A22 (recursion)
//   +-----+-----+   6. swap rows of A21 with the pivots of A22
//
// The data stay in the FP16 panel in global memory; there is no host
// synchronization.
//
// If state is not NULL, columns that could overflow are multiplied by powers of
// two: before each rank-1 update in the leaf, during step 3, and before step 4.
// This is done for the whole column, including the k rows of the full panel that
// are above A11 and A12.
static magma_int_t
hgetrf_recpanel_native(
    magma_int_t m, magma_int_t n, magma_int_t recnb,
    magmaHalf_ptr dA, magma_int_t ldda,
    magma_int_t *dipiv, magma_int_t *dipivinfo,
    magma_int_t *dinfo, magma_int_t gbstep,
    magmaHalf_ptr dinvA, magmaHalf_ptr dX,
    const magma_hgetrf_dynscale_t *state, magma_int_t k,
    magma_queue_t queue )
{
    const magmaHalf h_one     = __float2half_rn( MAGMA_S_ONE );
    const magmaHalf h_neg_one = __float2half_rn( MAGMA_S_NEG_ONE );

    if (n <= recnb) {
        if (state != NULL) {
            return magma_hgetf2_native_fused_dynscale( m, n, dA, ldda, dipiv, gbstep, dipivinfo, dinfo,
                                                       state->dbound, state->dfac, k, queue );
        }
        return magma_hgetf2_native_fused( m, n, dA, ldda, dipiv, gbstep, dipivinfo, dinfo, queue );
    }

    magma_int_t n1 = n / 2;
    magma_int_t n2 = n - n1;
    magma_int_t status;
    magma_hgetrf_dynscale_t state2;     // for the right half
    if (state != NULL) {
        state2 = magma_hgetrf_dynscale_offset( *state, n1 );
    }

    // factor the left half
    status = hgetrf_recpanel_native( m, n1, recnb, dA(0,0), ldda, dipiv, dipivinfo,
                                     dinfo, gbstep, dinvA, dX, state, k, queue );
    if (status != 0) return status;

    // update the right half
    setup_pivinfo( dipivinfo, dipiv, m, n1, queue );
    magma_hlaswp_rowparallel_native( n2, dA(0,n1), ldda, dA(0,n1), ldda, 0, n1, dipivinfo, queue );
    if (state == NULL) {
        magmablas_htrsm_work( MagmaLeft, MagmaLower, MagmaNoTrans, MagmaUnit,
                              n1, n2, MAGMA_S_ONE,
                              dA(0,0),  ldda,
                              dA(0,n1), ldda,
                              dX, magma_roundup(n1, 32), 1,
                              dinvA, magma_roundup(n1, 128)*128, queue );
    }
    else {
        magma_hgetrf_dynscale_trsm_native( MagmaLeft, n1, n2, dA(0,0), ldda, dA(0,n1), ldda,
                                           state2, queue );
        magma_hgetrf_dynscale_panel_native( k+m, n2, k, n1, dA(0,n1) - k, ldda, state2, queue );
    }
    magma_hgemm( MagmaNoTrans, MagmaNoTrans, m-n1, n2, n1,
                 h_neg_one, dA(n1,0),  ldda,
                            dA(0,n1),  ldda,
                 h_one,     dA(n1,n1), ldda, queue );

    // factor the right half
    status = hgetrf_recpanel_native( m-n1, n2, recnb, dA(n1,n1), ldda, dipiv+n1, dipivinfo,
                                     dinfo, gbstep+n1, dinvA, dX,
                                     (state == NULL ? NULL : &state2), k+n1, queue );
    if (status != 0) return status;

    // apply the pivots of the right half to the left half
    setup_pivinfo( dipivinfo, dipiv+n1, m-n1, n2, queue );
    adjust_ipiv( dipiv+n1, n2, n1, queue );
    magma_hlaswp_rowparallel_native( n1, dA(n1,0), ldda, dA(n1,0), ldda, n1, n, dipivinfo, queue );

    return 0;
}


/***************************************************************************//**
    Purpose
    -------
    magma_hgetrf_recpanel_native computes the LU factorization with partial
    pivoting of an M-by-N panel A in FP16, M >= N, on the GPU:
        A = P * L * U.
    It is the FP16 counterpart of magma_sgetrf_recpanel_native, and is used
    for the pivot search of magma_dgetrf_mpf_native.

    The panel is split recursively; panels of at most min(64, number of
    multiprocessors) columns are factored by magma_hgetf2_native_fused.

    This is an internal routine.

    Arguments
    ---------
    @param[in]
    m       INTEGER
            The number of rows of the panel A.  N <= M <= HGETF2_FUSED_MAX_M.

    @param[in]
    n       INTEGER
            The number of columns of the panel A.  0 <= N <= M.

    @param[in,out]
    dA      HALF array on the GPU, dimension (LDDA,N).
            On entry, the M-by-N panel to be factored.
            On exit, the factors L and U from the factorization A = P*L*U;
            the unit diagonal elements of L are not stored.

    @param[in]
    ldda    INTEGER
            The leading dimension of the array dA.  LDDA >= max(1,M).

    @param[out]
    dipiv   INTEGER array on the GPU, dimension (N).
            The pivot indices, relative to the panel (one-based).

    @param
    dipivinfo  INTEGER array on the GPU, dimension (M).
            Workspace.

    @param[in,out]
    dinfo   INTEGER, stored on the GPU.
            If dinfo is zero on entry and column k of the panel has no
            nonzero pivot candidate, it is set to gbstep + k (one-based).

    @param[in]
    gbstep  INTEGER
            The offset of the panel in the full matrix, used for dinfo.

    @param
    dinvA   HALF array on the GPU, dimension (roundup(N/2, 128) * 128).
            Workspace for magmablas_htrsm_work.

    @param
    dX      HALF array on the GPU, dimension (roundup(N/2, 32) * (N - N/2)).
            Workspace for magmablas_htrsm_work.

    @param[in]
    queue   magma_queue_t
            Queue to execute in.

    @param[in]
    update_queue   magma_queue_t
            The queue of the caller's trailing matrix update, if different
            from queue. The fused kernel needs all of its thread blocks to be
            resident at the same time, so the panel waits for the work queued
            on update_queue, and update_queue waits for the panel.

    @return
      -     = 0:  successful exit
      -     < 0:  if -i, the i-th argument had an illegal value,
                  or a kernel could not be launched.
      -     MAGMA_ERR_NOT_SUPPORTED: M > HGETF2_FUSED_MAX_M.

    @ingroup magma_getrf_panel
*******************************************************************************/
extern "C" magma_int_t
magma_hgetrf_recpanel_native(
    magma_int_t m, magma_int_t n,
    magmaHalf_ptr dA, magma_int_t ldda,
    magma_int_t *dipiv, magma_int_t *dipivinfo,
    magma_int_t *dinfo, magma_int_t gbstep,
    magmaHalf_ptr dinvA, magmaHalf_ptr dX,
    magma_queue_t queue, magma_queue_t update_queue )
{
    magma_int_t arginfo = 0;
    if (m < 0) {
        arginfo = -1;
    } else if (n < 0 || n > m) {
        arginfo = -2;
    } else if (ldda < max(1,m)) {
        arginfo = -4;
    }

    if (arginfo != 0) {
        magma_xerbla( __func__, -(arginfo) );
        return arginfo;
    }

    if (m == 0 || n == 0) return 0;

    const magma_int_t recnb = min( 64, magma_getdevice_multiprocessor_count() );

    // Fence the caller's update queue once for the panel, including all
    // recursive leaves (see update_queue above).
    magma_event_t fence = NULL;
    if (queue != update_queue) {
        magma_event_create_untimed( &fence );
        magma_event_record( fence, update_queue );
        magma_queue_wait_event( queue, fence );
    }

    arginfo = hgetrf_recpanel_native( m, n, recnb, dA, ldda, dipiv, dipivinfo,
                                      dinfo, gbstep, dinvA, dX, NULL, 0, queue );

    if (fence != NULL) {
        magma_event_record( fence, queue );
        magma_queue_wait_event( update_queue, fence );
        magma_event_destroy( fence );
    }
    return arginfo;
}


/***************************************************************************//**
    Purpose
    -------
    magma_hgetrf_recpanel_dynscale_native is magma_hgetrf_recpanel_native with
    column-wise dynamic scaling: columns that could overflow are multiplied by
    powers of two, see control/hgetrf_dynscale.h.

    state has the bounds for the columns of the panel on entry. On exit, column
    c of the panel holds the factors of the input column times the factor that
    has been multiplied into state.dfac[c]. dinvA and dX are not needed.

    This is an internal routine of magma_dhgetrf_expert_native.

    @see magma_hgetrf_recpanel_native
    @ingroup magma_getrf_panel
*******************************************************************************/
extern "C" magma_int_t
magma_hgetrf_recpanel_dynscale_native(
    magma_int_t m, magma_int_t n,
    magmaHalf_ptr dA, magma_int_t ldda,
    magma_int_t *dipiv, magma_int_t *dipivinfo,
    magma_int_t *dinfo, magma_int_t gbstep,
    magma_hgetrf_dynscale_t state, magma_queue_t queue )
{
    if (m == 0 || n == 0) return 0;

    const magma_int_t recnb = min( 64, magma_getdevice_multiprocessor_count() );
    return hgetrf_recpanel_native( m, n, recnb, dA, ldda, dipiv, dipivinfo,
                                   dinfo, gbstep, NULL, NULL, &state, 0, queue );
}
