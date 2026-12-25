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
#include "hgetrf_dynscale.h"

// Indices refer to the original (untransposed) matrix A; dAT holds A^T in FP16.
#define dAT(i_, j_) (dAT + (size_t)(i_)*lddat + (j_))

/***************************************************************************//**
    Purpose
    -------
    DHGETRF_EXPERT_NATIVE computes an LU factorization of a general M-by-N double
    precision matrix A using partial pivoting with row interchanges, on the
    GPU only. The factorization itself is done in half precision (FP16);
    the input and the factors are stored in double precision.

    The factorization has the form
        A = P * L * U
    where P is a permutation matrix, L is lower triangular with unit
    diagonal elements (lower trapezoidal if m > n), and U is upper
    triangular (upper trapezoidal if m < n).

    Before the conversion to FP16, each column of A is scaled by a power of
    two, so that its largest entry is in [0.5, 1)
    (magmablas_dtranspose_dp2hp_colscaled). This keeps the factorization
    inside the FP16 range for many matrices; it does not change the pivots
    in exact arithmetic. The scaling is undone on U in FP64
    (magmablas_htranspose_hp2dp_unscaled).

    The factors have FP16 accuracy: the backward error |A - P*L*U| / |A|
    is of the order of the FP16 unit roundoff (2^-11) times a modest
    function of n, not of FP64. The factors can be used, for instance, as a
    preconditioner in iterative refinement. Entries that underflow in FP16
    after the scaling are lost.

    The entries can still grow during the elimination, and overflow in FP16.
    If DYNSCALE = MagmaFalse, this is not prevented, but it is reported in INFO:
    all entries of the factors are checked when they are converted to FP64.

    If DYNSCALE = MagmaTrue, column-wise dynamic scaling avoids the overflow
    (Algorithm 5 of the second reference below). The growth is followed during
    the factorization: before each update, the entries of each column after the
    update are bounded in FP32, using |L| <= 1. If the bound exceeds 60000
    (rank-1 updates in the panel) or 32768 (triangular solves and block
    updates), it is computed again from the largest entry of the column, and if
    it is still too large, the column is multiplied by a power of two before the
    update. All factors are included in the final unscaling of U. Nothing is
    computed twice, and all decisions are made on the GPU. If no column is
    scaled, the result is the same as with DYNSCALE = MagmaFalse.

    The dynamic scaling is meant to give finite factors, not accurate ones: in a
    column that is multiplied by a small factor, small entries underflow. If a
    column grows by more than about 2^{30}, all of it can become zero; this
    gives a zero U(i,i), reported in INFO, or a factorization that is useless as
    a preconditioner. The caller should still check the residual.

    This is the right-looking Level 3 BLAS version of the algorithm. Each
    panel is factored by magma_hgetrf_recpanel_native.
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

    @param[in]
    nb      INTEGER
            The panel width; if NB <= 0, magma_get_dhgetrf_nb is used.
            With DYNSCALE = MagmaTrue, at most 1024 is used.

    @param[in]
    dynscale  magma_bool_t
      -     = MagmaTrue:   use column-wise dynamic scaling against overflow
      -     = MagmaFalse:  do not use it

    @param[out]
    info    INTEGER
      -     = 0:  successful exit
      -     < 0:  if INFO = -i, the i-th argument had an illegal value
                  or another error occured, such as memory allocation failed.
      -     > 0:  if INFO = i, and i is
                  <= min(M,N): U(i,i) is exactly zero in FP16. The
                       factorization has been completed, but the factor U is
                       exactly singular, and division by zero will occur if it
                       is used to solve a system of equations.
                       This can also happen for a matrix that is nonsingular in
                       FP64, if it is singular after rounding to FP16.
                  > min(M,N): the factors have Inf or NaN, and must not be
                       used. Column i - min(M,N) is the first column with such
                       an entry. The reason is overflow in FP16, or Inf or NaN
                       in A. This is reported also if some U(i,i) is zero.

    Further Details
    ---------------
    The FP16 factorization is the one used for the pivots in:
    N. Sahraneshinsamani, S. Catalan, and J. R. Herrero, "Mixed-precision
    pre-pivoting strategy for the LU factorization," The Journal of
    Supercomputing, vol. 81, art. 87, 2025.
    https://doi.org/10.1007/s11227-024-06523-w

    The column-wise dynamic scaling is Algorithm 5 (predictive pre-update
    scaling) of the following paper, except that the largest entry of a column
    is computed only if the bound is too large, not after each update:
    N. Sahraneshinsamani, J. I. Aliaga, S. Catalan, and J. R. Herrero,
    "Pivoting and Scaling Policies for Half-Precision LU Factorization,"
    ACM Transactions on Mathematical Software, 2026.
    https://doi.org/10.1145/3872852

    @ingroup magma_getrf
*******************************************************************************/
extern "C" magma_int_t
magma_dhgetrf_expert_native(
    magma_int_t m, magma_int_t n,
    magmaDouble_ptr dA, magma_int_t ldda,
    magma_int_t *ipiv,
    magma_int_t nb, magma_bool_t dynscale,
    magma_int_t *info )
{
    const magmaHalf h_one     = (magmaHalf)  1.0f;
    const magmaHalf h_neg_one = (magmaHalf) -1.0f;

    *info = 0;
    if (m < 0) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (ldda < max(1,m)) {
        *info = -4;
    } else if (dynscale != MagmaTrue && dynscale != MagmaFalse) {
        *info = -7;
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

    const magma_int_t minmn  = min(m, n);
    nb = min(minmn, (nb > 0 ? nb : magma_get_dhgetrf_nb(m, n)));
    if (dynscale == MagmaTrue) {
        nb = min(nb, HGETRF_DYNSCALE_NB);
    }
    const magma_int_t lddat  = magma_roundup(n, 32);
    const magma_int_t ldp    = magma_roundup(m, 32);
    const magma_int_t lddx   = magma_roundup(n, 32);
    const magma_int_t lddinv = magma_roundup(nb, 128) * 128;

    magmaHalf_ptr dAT = NULL, dpanel = NULL, dinvA = NULL, dX = NULL;
    float *dfwork = NULL;
    magmaDouble_ptr dscale = NULL;
    magma_int_t *diwork = NULL;
    magma_device_t cdev;
    magma_queue_t queue;

    magma_getdevice( &cdev );
    magma_queue_create( cdev, &queue );

    if (MAGMA_SUCCESS != magma_imalloc( &diwork, size_t(m) + minmn + 2 ) ||
        MAGMA_SUCCESS != magma_dmalloc( &dscale, n ) ||
        MAGMA_SUCCESS != magma_malloc( (void**)&dAT, size_t(lddat) * m * sizeof(magmaHalf) ) ||
        MAGMA_SUCCESS != magma_malloc( (void**)&dpanel, size_t(ldp) * nb * sizeof(magmaHalf) ) ||
        MAGMA_SUCCESS != magma_malloc( (void**)&dinvA, size_t(lddinv) * sizeof(magmaHalf) ) ||
        MAGMA_SUCCESS != magma_malloc( (void**)&dX, size_t(lddx) * nb * sizeof(magmaHalf) ) ||
        (dynscale == MagmaTrue && MAGMA_SUCCESS != magma_smalloc( &dfwork, 6*n + nb ))) {
        *info = MAGMA_ERR_DEVICE_ALLOC;
        goto cleanup;
    }

    {
        // Data path. All data stay in GPU memory; only ipiv and info are
        // copied to the host at the end. All work is ordered on one queue.
        //
        //   dA (FP64) --magmablas_dtranspose_dp2hp_colscaled--> dAT (FP16)
        //       column k of A scaled by dscale[k] = 2^e (dscale is FP64);
        //       dAT = (A*S)^T uses a quarter of the memory of A, and the rows
        //       of A are contiguous, for the swaps
        //   for the panel j:j+ib-1, in FP16:
        //       A(j:m-1, j:j+ib-1) --htranspose--> dpanel (column major)
        //       dpanel: magma_hgetrf_recpanel_native -> L, U of the panel, dipiv
        //       dAT: row swaps in all n columns (magma_hlaswp_columnserial)
        //       dpanel --htranspose--> A(j:m-1, j:j+ib-1) in dAT
        //       htrsm  U12 = L11^{-1} A12
        //       hgemm  A22 = A22 - L21 * U12
        //   dAT --magmablas_htranspose_hp2dp_unscaled--> dA (FP64);
        //       column k of U is divided by dscale[k], exactly; L is unchanged
        //
        // With dynamic scaling, in addition (the factors are recorded in dscale):
        //   panel:   magma_hgetrf_recpanel_dynscale_native scales columns of
        //            dpanel; dfac holds the factors, that are then applied to
        //            the rows above the panel, A(0:j-1, j:j+ib-1)
        //   htrsm:   scales columns of A(0:m-1, j+ib:n-1) if U12 could overflow
        //   before hgemm: scales these columns if A22 could overflow
        //   after hgemm:  computes the bounds again, from A22, if they are large
        //
        // diwork: pivinfo (m), dipiv (minmn), dinfo (1), dnonfinite (1)
        // dfwork: dbound (n), dsum (n), drow (n), dstep (n), dwork (2*n), dfac (nb)
        magma_int_t *dipivinfo  = diwork;
        magma_int_t *dipiv      = diwork + m;
        magma_int_t *dinfo      = dipiv + minmn;
        magma_int_t *dnonfinite = dinfo + 1;
        float *dbound = dfwork;
        float *dsum   = dbound + n;
        float *drow   = dsum + n;
        float *dstep  = drow + n;
        float *dwork  = dstep + n;
        float *dfac   = dwork + 2*n;
        magma_memset_async( dinfo, 0, 2*sizeof(magma_int_t), queue );
        if (dynscale == MagmaTrue) {
            // the entries of the scaled matrix are at most 1
            magmablas_slaset( MagmaFull, n, 1, MAGMA_S_ONE, MAGMA_S_ONE, dbound, n, queue );
            magma_memset_async( dwork, 0xff, n*sizeof(float), queue );
        }
        magmablas_dtranspose_dp2hp_colscaled( m, n, dA, ldda, dAT, lddat, dscale, queue );

        for (magma_int_t j = 0; j < minmn; j += nb) {
            const magma_int_t ib   = min(nb, minmn-j);
            const magma_int_t next = j + ib;

            // factor the panel A(j:m, j:next) with partial pivoting
            magmablas_htranspose( ib, m-j, dAT(j,j), lddat, dpanel, ldp, queue );
            if (dynscale == MagmaFalse) {
                *info = magma_hgetrf_recpanel_native( m-j, ib, dpanel, ldp, dipiv+j, dipivinfo, dinfo, j,
                                                      dinvA, dX, queue, queue );
            }
            else {
                magma_hgetrf_dynscale_t state = { dbound+j, dsum+j, drow+j, dstep+j, dfac, NULL };
                magmablas_slaset( MagmaFull, ib, 1, MAGMA_S_ONE, MAGMA_S_ONE, dfac, ib, queue );
                *info = magma_hgetrf_recpanel_dynscale_native( m-j, ib, dpanel, ldp, dipiv+j, dipivinfo,
                                                               dinfo, j, state, queue );
            }
            if (*info != 0) {
                break;
            }
            adjust_ipiv( dipiv+j, ib, j, queue );

            // apply the row interchanges to all columns, then put the panel back
            magma_hlaswp_columnserial( n, dAT, lddat, j+1, next, dipiv, queue );
            magmablas_htranspose( m-j, ib, dpanel, ldp, dAT(j,j), lddat, queue );

            if (dynscale == MagmaTrue) {
                // the rows above the panel get the factors of the panel columns
                magma_hgetrf_scale_columns_native( j, ib, dAT(0,j), lddat, dfac, dscale+j, NULL, queue );
            }

            // solve for the block row of U, then update the trailing matrix
            if (n > next) {
                if (dynscale == MagmaFalse) {
                    magmablas_htrsm_work( MagmaRight, MagmaUpper, MagmaNoTrans, MagmaUnit,
                                          n-next, ib,
                                          MAGMA_S_ONE, dAT(j, j   ), lddat,
                                                       dAT(j, next), lddat,
                                          dX, lddx, 1, dinvA, lddinv, queue );
                }
                else {
                    magma_hgetrf_dynscale_t state = { dbound+next, dsum+next, drow+next, dstep+next, NULL, dscale+next };
                    magma_hgetrf_dynscale_trsm_native( MagmaRight, ib, n-next, dAT(j,j), lddat,
                                                       dAT(j,next), lddat, state, queue );
                    magma_hgetrf_dynscale_trailing_native( m, n-next, j, ib, dAT(0,next), lddat,
                                                           dwork, state, queue );
                }
                if (m > next) {
                    magma_hgemm( MagmaNoTrans, MagmaNoTrans,
                                 n-next, m-next, ib,
                                 h_neg_one, dAT(j,    next), lddat,
                                            dAT(next, j   ), lddat,
                                 h_one,     dAT(next, next), lddat, queue );
                    if (dynscale == MagmaTrue) {
                        magma_hgetrf_dynscale_t state = { dbound+next, dsum+next, drow+next, dstep+next, NULL, dscale+next };
                        magma_hgetrf_dynscale_bounds_native( m-next, n-next, dAT(next,next), lddat,
                                                             dwork, state, queue );
                    }
                }
            }
        }

        if (*info == 0) {
            magmablas_htranspose_hp2dp_unscaled( n, m, dAT, lddat, dA, ldda, dscale, dnonfinite, queue );
            magma_igetvector_async( minmn, dipiv, 1, ipiv, 1, queue );
            magma_int_t status[2];
            magma_igetvector( 2, dinfo, 1, status, 1, queue );
            // status[1] is n-c, if c = 0, ..., n-1 is the first column with Inf or NaN
            *info = (status[1] == 0 ? status[0] : minmn + n - status[1] + 1);
        }
        magma_queue_sync( queue );
    }

cleanup:
    magma_queue_destroy( queue );
    magma_free( diwork );
    magma_free( dfwork );
    magma_free( dX );
    magma_free( dinvA );
    magma_free( dpanel );
    magma_free( dAT );
    magma_free( dscale );

    return *info;
}

#undef dAT


/***************************************************************************//**
    Purpose
    -------
    DHGETRF_NATIVE computes an LU factorization of a general M-by-N double
    precision matrix A in FP16, on the GPU only. It is magma_dhgetrf_expert_native
    with the default panel width and with column-wise dynamic scaling against
    overflow; the other arguments are the same. The scaling can be switched off
    in magma_dhgetrf_expert_native. The factors can be inaccurate if columns had
    to be scaled, so the caller should check the residual.

    @see magma_dhgetrf_expert_native
    @ingroup magma_getrf
*******************************************************************************/
extern "C" magma_int_t
magma_dhgetrf_native(
    magma_int_t m, magma_int_t n,
    magmaDouble_ptr dA, magma_int_t ldda,
    magma_int_t *ipiv,
    magma_int_t *info )
{
    return magma_dhgetrf_expert_native( m, n, dA, ldda, ipiv, 0, MagmaTrue, info );
}
