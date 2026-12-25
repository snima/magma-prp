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

// Indices refer to the original (untransposed) matrix A; dAT holds A^T in FP16.
#define dAT(i_, j_) (dAT + (size_t)(i_)*lddat + (j_))

/***************************************************************************//**
    Purpose
    -------
    DHGETRF_NATIVE computes an LU factorization of a general M-by-N double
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
    This is not prevented, but it is reported in INFO: all entries of the
    factors are checked when they are converted to FP64.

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

    Power-of-two scaling for LU factorization in FP16 is studied in:
    N. Sahraneshinsamani, J. I. Aliaga, S. Catalan, and J. R. Herrero,
    "Pivoting and Scaling Policies for Half-Precision LU Factorization,"
    ACM Transactions on Mathematical Software, 2026.
    https://doi.org/10.1145/3872852

    @ingroup magma_getrf
*******************************************************************************/
extern "C" magma_int_t
magma_dhgetrf_native(
    magma_int_t m, magma_int_t n,
    magmaDouble_ptr dA, magma_int_t ldda,
    magma_int_t *ipiv,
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
    const magma_int_t nb     = min(minmn, magma_get_dhgetrf_nb(m, n));
    const magma_int_t lddat  = magma_roundup(n, 32);
    const magma_int_t ldp    = magma_roundup(m, 32);
    const magma_int_t lddx   = magma_roundup(n, 32);
    const magma_int_t lddinv = magma_roundup(nb, 128) * 128;

    magmaHalf_ptr dAT = NULL, dpanel = NULL, dinvA = NULL, dX = NULL;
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
        MAGMA_SUCCESS != magma_malloc( (void**)&dX, size_t(lddx) * nb * sizeof(magmaHalf) )) {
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
        // diwork: pivinfo (m), dipiv (minmn), dinfo (1), dnonfinite (1)
        magma_int_t *dipivinfo  = diwork;
        magma_int_t *dipiv      = diwork + m;
        magma_int_t *dinfo      = dipiv + minmn;
        magma_int_t *dnonfinite = dinfo + 1;
        magma_memset_async( dinfo, 0, 2*sizeof(magma_int_t), queue );
        magmablas_dtranspose_dp2hp_colscaled( m, n, dA, ldda, dAT, lddat, dscale, queue );

        for (magma_int_t j = 0; j < minmn; j += nb) {
            const magma_int_t ib   = min(nb, minmn-j);
            const magma_int_t next = j + ib;

            // factor the panel A(j:m, j:next) with partial pivoting
            magmablas_htranspose( ib, m-j, dAT(j,j), lddat, dpanel, ldp, queue );
            *info = magma_hgetrf_recpanel_native( m-j, ib, dpanel, ldp, dipiv+j, dipivinfo, dinfo, j,
                                                  dinvA, dX, queue, queue );
            if (*info != 0) {
                break;
            }
            adjust_ipiv( dipiv+j, ib, j, queue );

            // apply the row interchanges to all columns, then put the panel back
            magma_hlaswp_columnserial( n, dAT, lddat, j+1, next, dipiv, queue );
            magmablas_htranspose( m-j, ib, dpanel, ldp, dAT(j,j), lddat, queue );

            // solve for the block row of U, then update the trailing matrix
            if (n > next) {
                magmablas_htrsm_work( MagmaRight, MagmaUpper, MagmaNoTrans, MagmaUnit,
                                      n-next, ib,
                                      MAGMA_S_ONE, dAT(j, j   ), lddat,
                                                   dAT(j, next), lddat,
                                      dX, lddx, 1, dinvA, lddinv, queue );
                if (m > next) {
                    magma_hgemm( MagmaNoTrans, MagmaNoTrans,
                                 n-next, m-next, ib,
                                 h_neg_one, dAT(j,    next), lddat,
                                            dAT(next, j   ), lddat,
                                 h_one,     dAT(next, next), lddat, queue );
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
    magma_free( dX );
    magma_free( dinvA );
    magma_free( dpanel );
    magma_free( dAT );
    magma_free( dscale );

    return *info;
}

#undef dAT
