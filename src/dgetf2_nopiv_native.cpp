/*
   -- MAGMA (version 2.5.4) --
   Univ. of Tennessee, Knoxville
   Univ. of California, Berkeley
   Univ. of Colorado, Denver
   @date October 2020

   @author Azzam Haidar
   @author Tingxing Dong

   This is a modified version. Non PIVOTING version.
   */
#include "magma_internal.h"
#include "batched_kernel_param.h"

static magma_int_t
magma_dgetf2_nopiv_blocked_native(
		magma_int_t m, magma_int_t n,
		magmaDouble_ptr dA, magma_int_t ldda,
		magma_int_t *dinfo,
		magma_int_t gbstep, magma_queue_t queue)

{

	magma_int_t arginfo = 0;
	if (m < 0) {
		arginfo = -1;
	} else if (n < 0 ) {
		arginfo = -2;
	} else if (ldda < max(1,m)) {
		arginfo = -4;
	}

	if (arginfo != 0) {
		magma_xerbla( __func__, -(arginfo) );
		return arginfo;
	}

	// Quick return if possible
	if (m == 0 || n == 0) {
		return arginfo;
	}

	magma_int_t nb = 64;

	magma_int_t min_mn = min(m, n);
	magma_int_t j, ib;

	for (j = 0; j < min_mn; j += nb) {
		ib = min(nb, min_mn - j);
#define dA(i, j)  (dA + (i) + (j)*ldda) // Column-wise

		magma_dscal_dger_nopiv_native(ib, ib, 0, dA(j, j), ldda, dinfo, gbstep, queue);

		magma_int_t rem_m = m - (j + ib);
		magma_int_t rem_n = n - (j + ib);
		if (rem_m > 0) {
			magma_dtrsm( MagmaRight, MagmaUpper, MagmaNoTrans, MagmaNonUnit,
					rem_m, ib, MAGMA_D_ONE,
					dA(j, j), ldda,
					dA(j+ib, j), ldda, queue );
		}
		if (rem_n > 0) {
			magma_dtrsm( MagmaLeft, MagmaLower, MagmaNoTrans, MagmaUnit,
					ib, rem_n, MAGMA_D_ONE,
					dA(j, j), ldda,
					dA(j, j+ib), ldda, queue );
		}
		if (rem_m > 0 && rem_n > 0) {
			magma_dgemm( MagmaNoTrans, MagmaNoTrans,
					rem_m, rem_n, ib,
					MAGMA_D_NEG_ONE, dA(j+ib, j   ), ldda,
					dA(j   , j+ib), ldda,
					MAGMA_D_ONE,     dA(j+ib, j+ib), ldda,
					queue);
		}
	}

		return 0;
	}
	/****************************************************************************
	  Purpose
	  -------
	  DGETF2 computes an LU factorization of a general M-by-N matrix A
	  using partial pivoting with row interchanges.

	  The factorization has the form
	  A = P * L * U
	  where P is a permutation matrix, L is lower triangular with unit
	  diagonal elements (lower trapezoidal if m > n), and U is upper
	  triangular (upper trapezoidal if m < n).

	  This is the right-looking Level 3 BLAS version of the algorithm.

	  This is a GPU-only routine. The host CPU is not used.

	  Arguments
	  ---------
	  @param[in]
	  m       INTEGER
	  The number of rows of each matrix A.  M >= 0.

	  @param[in]
	  n       INTEGER
	  The number of columns of each matrix A.  N >= 0.

	  @param[in,out]
	  dA      A DOUBLE PRECISION array on the GPU, dimension (LDDA,N).
	  On entry, an M-by-N matrix to be factored.
	  On exit, the factors L and U from the factorization
	  A = P*L*U; the unit diagonal elements of L are not stored.

	  @param[in]
	  ldda    INTEGER
	  The leading dimension of A.  LDDA >= max(1,M).

	  @param[out]
	  dipiv   An INTEGER array, dimension (min(M,N))
	  The pivot indices; for 1 <= i <= min(M,N), row i of the
	  matrix was interchanged with row IPIV(i).

	  @param[out]
	  dipivinfo  An INTEGER array, for internal use.

	  @param[out]
	  dinfo         INTEGER, stored on the GPU
	  -     = 0:  successful exit
	  -     < 0:  if INFO = -i, the i-th argument had an illegal value
	  or another error occured, such as memory allocation failed.
	  -     > 0:  if INFO = i, U(i,i) is exactly zero. The factorization
	  has been completed, but the factor U is exactly
	  singular, and division by zero will occur if it is used
	  to solve a system of equations.

	  @param[in]
	  gbstep  INTEGER
	  internal use.

	  @param[in]
	  queue   magma_queue_t
	  Queue to execute in.

	  @param[in]
	  update_queue   magma_queue_t
	  Internal use.

	  This is an internal routine.

	  @ingroup magma_getf2_batched
	 *******************************************************************************/
	extern "C" magma_int_t
		magma_dgetf2_nopiv_native(
				magma_int_t m, magma_int_t n,
				magmaDouble_ptr dA, magma_int_t ldda,
				magma_int_t *dinfo, magma_int_t gbstep,
				magma_queue_t queue)
		{
			magma_dgetf2_nopiv_blocked_native(m, n, dA, ldda, dinfo, gbstep, queue);
			return 0;
		}
