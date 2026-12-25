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
*/
#include "magma_internal.h"
#include "batched_kernel_param.h"

// Indices refer to the original (untransposed) matrix A; dAT holds A^T.
#define dAT(i_, j_) (dAT + (size_t)(i_)*lddat + (j_))

/******************************************************************************/
// Updates the columns col:col+cols-1 of A with the panel j:j+ib-1:
// solves for the block row of U, then updates the rows below the panel.
// The gemm waits for the lower part of the panel (event lower_ready).
static void
dgetrf_mpf_update_columns(
    magma_int_t m, magma_int_t j, magma_int_t ib,
    magma_int_t col, magma_int_t cols,
    magmaDouble_ptr dAT, magma_int_t lddat,
    magma_event_t lower_ready, magma_queue_t queue )
{
    const double c_one     = MAGMA_D_ONE;
    const double c_neg_one = MAGMA_D_NEG_ONE;

    if (cols == 0) return;
    magma_dtrsm( MagmaRight, MagmaUpper, MagmaNoTrans, MagmaUnit,
                 cols, ib,
                 c_one, dAT(j, j  ), lddat,
                        dAT(j, col), lddat, queue );
    if (m > j + ib) {
        magma_queue_wait_event( queue, lower_ready );
        magma_dgemm( MagmaNoTrans, MagmaNoTrans,
                     cols, m-j-ib, ib,
                     c_neg_one, dAT(j,    col), lddat,
                                dAT(j+ib, j  ), lddat,
                     c_one,     dAT(j+ib, col), lddat, queue );
    }
}


/******************************************************************************/
// Factors the panel j:j+ib-1 again, in FP64 with partial pivoting, when the
// pivots chosen in FP16 give an exactly zero pivot in FP64.
// This happens if A is singular, or if rounding in FP16 chose a row that is
// zero in FP64 while another candidate is not (e.g., two candidates that
// are equal in FP16). The FP16 row interchanges are first undone in all
// columns, so that dipiv holds only the FP64 pivots, as in magma_dgetrf_native.
// The caller makes sure that all queues are idle.
// On exit, dAT(j:m-1, j:j+ib-1) holds L11, U11 and L21.
static void
dgetrf_mpf_repivot_panel(
    magma_int_t m, magma_int_t n, magma_int_t j, magma_int_t ib,
    magmaDouble_ptr dAT, magma_int_t lddat,
    magmaDouble_ptr dpanel, magma_int_t ldp,
    magma_int_t *dipiv, magma_int_t *dipivinfo, magma_int_t *dinfo,
    magma_event_t events[2], magma_queue_t queue, magma_queue_t update_queue )
{
    const magma_int_t next  = j + ib;
    const magma_int_t recnb = 32;  // as in magma_dgetrf_native

    // undo the FP16 row interchanges, in reverse order
    magma_dlaswp_columnserial( n, dAT, lddat, next, j+1, dipiv, queue );

    magmablas_dtranspose( ib, m-j, dAT(j,j), lddat, dpanel, ldp, queue );
    magma_dgetrf_recpanel_native( m-j, ib, recnb, dpanel, ldp, dipiv+j, dipivinfo,
                                  dinfo, j, events, queue, update_queue );
    adjust_ipiv( dipiv+j, ib, j, queue );
    magmablas_dtranspose( m-j, ib, dpanel, ldp, dAT(j,j), lddat, queue );

    // apply the FP64 row interchanges to the columns left and right of the panel
    magma_dlaswp_columnserial( j,      dAT,           lddat, j+1, next, dipiv, queue );
    magma_dlaswp_columnserial( n-next, dAT(0, next),  lddat, j+1, next, dipiv, queue );
}


/***************************************************************************//**
    Purpose
    -------
    DGETRF_MPF_NATIVE computes an LU factorization of a general M-by-N
    matrix A using partial pivoting with row interchanges, on the GPU only.
    The pivots are chosen in half precision (FP16), and the factorization
    itself is done in double precision (mixed-precision panel
    factorization, MPF).

    The factorization has the form
        A = P * L * U
    where P is a permutation matrix, L is lower triangular with unit
    diagonal elements (lower trapezoidal if m > n), and U is upper
    triangular (upper trapezoidal if m < n).

    This is the right-looking Level 3 BLAS version of the algorithm, with a
    lookahead of one panel. For each panel:
      1. an FP16 copy of the panel is factored with partial pivoting
         (magma_hgetrf_recpanel_native) to find the row interchanges.
         In the copy, each column of the panel is scaled by a power of two,
         so that its largest entry is in [0.5, 1)
         (magmablas_dtranspose_dp2hp_scaled). This keeps the pivot search
         inside the FP16 range; the scaling of columns does not change the
         pivots in exact arithmetic, and the FP64 data are not scaled.
         Only the pivots are kept; the FP16 factors are discarded.
      2. the row interchanges are applied to the FP64 matrix,
      3. the FP64 diagonal block is factored without pivoting
         (magma_dgetf2_nopiv_native), and the FP64 block column of L is
         computed with a triangular solve, and
      4. the FP64 trailing matrix is updated (dtrsm and dgemm).

    The factors have FP64 accuracy, as with magma_dgetrf_native, as long as
    the pivots chosen in FP16 keep the growth small. Since the pivot search
    uses rounded values, P may differ from the one chosen by
    magma_dgetrf_native when candidates are close.

    If a pivot chosen in FP16 is exactly zero in FP64, which happens when A
    is singular or when rounding in FP16 chose a row that is zero in FP64,
    that panel is factored again in FP64 with partial pivoting, as in
    magma_dgetrf_native. To detect this, the host waits once per panel for
    the FP64 factorization of the diagonal block. The value of INFO is
    therefore the same as in LAPACK: the first exactly zero U(i,i) with FP64
    partial pivoting in that panel.

    The FP16 panel kernel supports at most HGETF2_FUSED_MAX_M (51200) rows.
    For larger M, this routine calls magma_dgetrf_native instead.

    Arguments
    ---------
    @param[in]
    m       INTEGER
            The number of rows of the matrix A.  M >= 0.

    @param[in]
    n       INTEGER
            The number of columns of the matrix A.  N >= 0.

    @param[in,out]
    dA      DOUBLE PRECISION array on the GPU, dimension (LDDA,N).
            On entry, the M-by-N matrix to be factored.
            On exit, the factors L and U from the factorization
            A = P*L*U; the unit diagonal elements of L are not stored.

    @param[in]
    ldda    INTEGER
            The leading dimension of the array A.  LDDA >= max(1,M).

    @param[out]
    ipiv    INTEGER array, dimension (min(M,N))
            The pivot indices; for 1 <= i <= min(M,N), row i of the
            matrix was interchanged with row IPIV(i).

    @param[out]
    info    INTEGER
      -     = 0:  successful exit
      -     < 0:  if INFO = -i, the i-th argument had an illegal value
                  or another error occured, such as memory allocation failed.
      -     > 0:  if INFO = i, U(i,i) is exactly zero. The factorization
                  has been completed, but the factor U is exactly
                  singular, and division by zero will occur if it is used
                  to solve a system of equations.

    Further Details
    ---------------
    The algorithm (MPF) is described in:
    N. Sahraneshinsamani, S. Catalan, and J. R. Herrero, "Mixed-precision
    pre-pivoting strategy for the LU factorization," The Journal of
    Supercomputing, vol. 81, art. 87, 2025.
    https://doi.org/10.1007/s11227-024-06523-w

    Power-of-two scaling for LU factorization in FP16 is studied in:
    N. Sahraneshinsamani, J. I. Aliaga, S. Catalan, and J. R. Herrero,
    "Pivoting and Scaling Policies for Half-Precision LU Factorization,"
    ACM Transactions on Mathematical Software, 2026.
    https://doi.org/10.1145/3872852

    @ingroup magma_getrf
*******************************************************************************/
extern "C" magma_int_t
magma_dgetrf_mpf_native(
    magma_int_t m, magma_int_t n,
    magmaDouble_ptr dA, magma_int_t ldda,
    magma_int_t *ipiv,
    magma_int_t *info )
{
    *info = 0;
    if (m < 0) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (ldda < max(1,m)) {
        *info = -4;
    }

    if (*info != 0) {
        magma_xerbla( __func__, -(*info) );
        return *info;
    }

    // Quick return if possible
    if (m == 0 || n == 0) {
        return *info;
    }

    // the FP16 panel kernel is limited in the number of rows
    if (m > HGETF2_FUSED_MAX_M) {
        return magma_dgetrf_native( m, n, dA, ldda, ipiv, info );
    }

    const magma_int_t minmn = min(m, n);
    const magma_int_t nb    = min(minmn, magma_get_dgetrf_mpf_nb(m, n));
    const magma_int_t ldp   = magma_roundup(m, 32);
    const magma_int_t lddat = (m == n ? ldda : magma_roundup(n, 32));
    const magma_int_t lddx  = magma_roundup(nb, 32);

    magmaDouble_ptr dAT = dA, dpanel = NULL, dscale = NULL;
    magmaHalf_ptr dhpanel = NULL, dinvA = NULL, dX = NULL;
    magma_int_t *diwork = NULL;
    magma_device_t cdev;
    magma_queue_t pivot_queue, lookahead_queue, trailing_queue;
    magma_event_t converted, pivots_ready, diag_ready, lower_ready, trailing_done;
    magma_event_t panel_events[2];

    magma_getdevice( &cdev );
    magma_queue_create( cdev, &pivot_queue );
    magma_queue_create( cdev, &lookahead_queue );
    magma_queue_create( cdev, &trailing_queue );
    magma_event_create_untimed( &converted );
    magma_event_create_untimed( &pivots_ready );
    magma_event_create_untimed( &diag_ready );
    magma_event_create_untimed( &lower_ready );
    magma_event_create_untimed( &trailing_done );
    magma_event_create_untimed( &panel_events[0] );
    magma_event_create_untimed( &panel_events[1] );

    if (MAGMA_SUCCESS != magma_imalloc( &diwork, size_t(m) + minmn + 3 ) ||
        MAGMA_SUCCESS != magma_dmalloc( &dpanel, size_t(ldp) * nb ) ||
        MAGMA_SUCCESS != magma_dmalloc( &dscale, nb ) ||
        MAGMA_SUCCESS != magma_malloc( (void**)&dhpanel, size_t(ldp) * nb * sizeof(magmaHalf) ) ||
        MAGMA_SUCCESS != magma_malloc( (void**)&dinvA, size_t(magma_roundup(nb, 128)) * 128 * sizeof(magmaHalf) ) ||
        MAGMA_SUCCESS != magma_malloc( (void**)&dX, size_t(lddx) * nb * sizeof(magmaHalf) ) ||
        (m != n && MAGMA_SUCCESS != magma_dmalloc( &dAT, size_t(lddat) * m ))) {
        *info = MAGMA_ERR_DEVICE_ALLOC;
        goto cleanup;
    }

    {
        // Data path. All data stay in GPU memory; only ipiv and info are
        // copied to the host at the end. A is stored transposed in dAT
        // (in place if m == n), so that the rows of A, which are swapped,
        // are contiguous. For the panel j:j+ib-1:
        //
        //   FP64, dAT                              FP16, dhpanel
        //   A(j:m-1, j:j+ib-1) --dtranspose_dp2hp_scaled--> panel, each column
        //                                                  scaled by 2^k
        //                                                    |
        //                                  magma_hgetrf_recpanel_native
        //                                                    |
        //   dipiv (GPU) <------------------- pivots ---------+ (FP16 L, U
        //     |                                                discarded)
        //     v
        //   row swaps of A in FP64 (magma_dlaswp_columnserial)
        //   A(j:m-1, j:j+ib-1) --dtranspose--> dpanel (FP64, column major)
        //       top ib-by-ib block:  magma_dgetf2_nopiv_native -> L11, U11
        //       rows below:          dtrsm, L21 = A21 * U11^{-1}
        //       (if some U11(i,i) is exactly zero: dgetrf_mpf_repivot_panel)
        //   dpanel --dtranspose--> A(j:m-1, j:j+ib-1) in dAT
        //   columns right of the panel, in FP64:
        //       dtrsm  U12 = L11^{-1} A12
        //       dgemm  A22 = A22 - L21 * U12
        //
        // Queues:
        //   lookahead_queue  FP16 copy, swaps in the panel, L11 and U11, and
        //                    the update of the next block column
        //   pivot_queue      FP16 panel factorization, pivots, and L21
        //   trailing_queue   swaps and update of the far columns; it is also
        //                    the update queue that magma_hgetrf_recpanel_native
        //                    fences around the FP16 panel kernel
        // The update of the far columns by panel j-1 is queued in step j,
        // after the FP16 panel of step j, and runs at the same time as the
        // FP64 factorization of panel j on the other queues.
        //
        // diwork: pivinfo (m), dipiv (minmn), FP16 info (1), FP64 info (1),
        // zero pivot in the FP64 diagonal block of the current panel (1)
        magma_int_t *dipivinfo = diwork;
        magma_int_t *dipiv     = diwork + m;
        magma_int_t *dhinfo    = dipiv + minmn;
        magma_int_t *dinfo     = dhinfo + 1;
        magma_int_t *dzero     = dinfo + 1;
        magma_int_t zero_pivot = 0;
        magma_memset_async( dhinfo, 0, 3 * sizeof(magma_int_t), lookahead_queue );
        if (m == n) {
            magmablas_dtranspose_inplace( m, dAT, lddat, lookahead_queue );
        }
        else {
            magmablas_dtranspose( m, n, dA, ldda, dAT, lddat, lookahead_queue );
        }

        for (magma_int_t j = 0; j < minmn; j += nb) {
            const magma_int_t ib    = min(nb, minmn-j);
            const magma_int_t next  = j + ib;
            const magma_int_t below = m - next;
            const magma_int_t near_cols = (next == minmn ? n-next : min(nb, minmn-next));

            // 1. pivots of the panel, from its scaled FP16 copy
            magmablas_dtranspose_dp2hp_scaled( ib, m-j, dAT(j,j), lddat, dhpanel, ldp, dscale, lookahead_queue );
            magma_event_record( converted, lookahead_queue );
            magma_queue_wait_event( pivot_queue, converted );
            // the trailing queue is the update queue, so the fused panel kernel
            // does not run concurrently with the trailing update
            *info = magma_hgetrf_recpanel_native( m-j, ib, dhpanel, ldp, dipiv+j, dipivinfo, dhinfo, j,
                                                  dinvA, dX, pivot_queue, trailing_queue );
            if (*info != 0) {
                break;
            }
            adjust_ipiv( dipiv+j, ib, j, pivot_queue );
            magma_event_record( pivots_ready, pivot_queue );

            // 2. row interchanges.
            // The far update of the previous panel does not touch the current
            // panel. Apply its pivots there first, to overlap the FP64 diagonal
            // factorization and lower solve with the rest of that update.
            const bool split_swaps = (j > 0 && n > next);
            magma_queue_wait_event( lookahead_queue, pivots_ready );
            if (split_swaps) {
                magma_queue_wait_event( trailing_queue, diag_ready );
                dgetrf_mpf_update_columns( m, j-nb, nb, next, n-next, dAT, lddat, lower_ready, trailing_queue );
                magma_queue_wait_event( trailing_queue, pivots_ready );
                magma_dlaswp_columnserial( j, dAT, lddat, j+1, next, dipiv, trailing_queue );
                magma_dlaswp_columnserial( n-next, dAT(0,next), lddat, j+1, next, dipiv, trailing_queue );
                magma_event_record( trailing_done, trailing_queue );
                magma_dlaswp_columnserial( ib, dAT(0,j), lddat, j+1, next, dipiv, lookahead_queue );
            }
            else {
                magma_dlaswp_columnserial( n, dAT, lddat, j+1, next, dipiv, lookahead_queue );
            }

            // 3. factor the FP64 diagonal block without pivoting, then solve
            // for the lower part of the panel on the pivot queue, while the
            // lookahead queue solves for the next block row of U.
            // The host checks that no pivot of the diagonal block is exactly
            // zero (magma_dgetrf_native also waits for the host once per
            // panel). Otherwise, the dtrsm below would divide by zero, so the
            // panel is factored again with FP64 partial pivoting.
            magmablas_dtranspose( ib, m-j, dAT(j,j), lddat, dpanel, ldp, lookahead_queue );
            *info = magma_dgetf2_nopiv_native( ib, ib, dpanel, ldp, dzero, j, lookahead_queue );
            if (*info != 0) {
                break;
            }
            magma_igetvector( 1, dzero, 1, &zero_pivot, 1, lookahead_queue );
            if (zero_pivot == 0) {
                magmablas_dtranspose( ib, ib, dpanel, ldp, dAT(j,j), lddat, lookahead_queue );
                magma_event_record( diag_ready, lookahead_queue );
                magma_queue_wait_event( pivot_queue, diag_ready );
                if (below > 0) {
                    magma_dtrsm( MagmaRight, MagmaUpper, MagmaNoTrans, MagmaNonUnit,
                                 below, ib,
                                 MAGMA_D_ONE, dpanel,    ldp,
                                              dpanel+ib, ldp, pivot_queue );
                    magmablas_dtranspose( below, ib, dpanel+ib, ldp, dAT(next,j), lddat, pivot_queue );
                }
                magma_event_record( lower_ready, pivot_queue );
            }
            else {
                // rare case: wait for all queues, and use one queue
                magma_queue_sync( pivot_queue );
                magma_queue_sync( trailing_queue );
                magma_memset_async( dzero, 0, sizeof(magma_int_t), lookahead_queue );
                dgetrf_mpf_repivot_panel( m, n, j, ib, dAT, lddat, dpanel, ldp,
                                          dipiv, dipivinfo, dinfo, panel_events,
                                          lookahead_queue, trailing_queue );
                magma_event_record( diag_ready, lookahead_queue );
                magma_event_record( lower_ready, lookahead_queue );
            }

            if (split_swaps) {
                magma_queue_wait_event( lookahead_queue, trailing_done );
            }
            dgetrf_mpf_update_columns( m, j, ib, next, near_cols, dAT, lddat, lower_ready, lookahead_queue );
        }

        magma_queue_wait_event( lookahead_queue, trailing_done );
        magma_queue_wait_event( lookahead_queue, lower_ready );
        if (*info == 0) {
            magma_igetvector_async( minmn, dipiv, 1, ipiv, 1, lookahead_queue );
            magma_igetvector_async( 1, dinfo, 1, info, 1, lookahead_queue );
        }
        if (m == n) {
            magmablas_dtranspose_inplace( m, dAT, lddat, lookahead_queue );
        }
        else {
            magmablas_dtranspose( n, m, dAT, lddat, dA, ldda, lookahead_queue );
        }
        magma_queue_sync( lookahead_queue );
    }

cleanup:
    magma_queue_sync( pivot_queue );
    magma_queue_sync( trailing_queue );
    magma_event_destroy( panel_events[1] );
    magma_event_destroy( panel_events[0] );
    magma_event_destroy( trailing_done );
    magma_event_destroy( lower_ready );
    magma_event_destroy( diag_ready );
    magma_event_destroy( pivots_ready );
    magma_event_destroy( converted );
    magma_queue_destroy( trailing_queue );
    magma_queue_destroy( lookahead_queue );
    magma_queue_destroy( pivot_queue );
    if (dAT != dA) {
        magma_free( dAT );
    }
    magma_free( diwork );
    magma_free( dX );
    magma_free( dinvA );
    magma_free( dhpanel );
    magma_free( dpanel );
    magma_free( dscale );

    return *info;
}

#undef dAT
