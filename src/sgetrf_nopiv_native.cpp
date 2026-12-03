/*
   -- MAGMA (version 2.5.4) --
   Univ. of Tennessee, Knoxville
   Univ. of California, Berkeley
   Univ. of Colorado, Denver
   @date October 2020

   @author Stan Tomov
   @author Mark Gates
   @author Nima Sahraneshinsamani
   @note   Native no-pivoting adaptation developed under the supervision and with
           conceptual contributions from Prof. José R. Herrero.


*/
#include "magma_internal.h"

/***************************************************************************//**
									       Purpose
									       -------
									       This is the modified version. NO PIVOTING version
									       DGETRF computes an LU factorization of a general M-by-N matrix A
									       using partial pivoting with row interchanges.

									       The factorization has the form
									       A = P * L * U
									       where P is a permutation matrix, L is lower triangular with unit
									       diagonal elements (lower trapezoidal if m > n), and U is upper
									       triangular (upper trapezoidal if m < n).

									       This is the right-looking Level 3 BLAS version of the algorithm.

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
									       ldda     INTEGER
									       The leading dimension of the array A.  LDDA >= max(1,M).

									       @param[out]
									       ipiv    INTEGER array, dimension (min(M,N))
									       The pivot indices; for 1 <= i <= min(M,N), row i of the
									       @param[out]
									       info    INTEGER
									       -     = 0:  successful exit
									       -     < 0:  if INFO = -i, the i-th argument had an illegal value
									       or another error occured, such as memory allocation failed.
									       -     > 0:  if INFO = i, U(i,i) is exactly zero. The factorization
									       has been completed, but the factor U is exactly
									       singular, and division by zero will occur if it is used
									       to solve a system of equations.

									       @param[in]
									       mode    magma_mode_t
									       -     = MagmaNative:  Factorize dA using GPU only mode.
									       -     = MagmaHybrid:  Factorize dA using Hybrid (CPU/GPU) mode.

									       @ingroup magma_getrf
									      *******************************************************************************/
	extern "C" magma_int_t
magma_sgetrf_nopiv_native_expert(
		magma_int_t m, magma_int_t n,
		magmaFloat_ptr sA, magma_int_t ldda,
		magma_int_t *info, magma_mode_t mode)
{
#ifdef HAVE_clBLAS
#define  dA(i_, j_) dA,  (dA_offset  + (i_)       + (j_)*ldda)
#define dAT(i_, j_) dAT, (dAT_offset + (i_)*lddat + (j_))
#define dAP(i_, j_) dAP, (             (i_)          + (j_)*maxm)
#else
#define  dA(i_, j_) (dA  + (i_)       + (j_)*ldda)
#define dAT(i_, j_) (dAT + (i_)*lddat + (j_))
#define dAP(i_, j_) (dAP + (i_)       + (j_)*maxm)
#define  sA(i_, j_) (sA  + (i_)       + (j_)*ldda)
#define sAT(i_, j_) (sAT + (i_)*lddat + (j_))
#define sAP(i_, j_) (sAP + (i_)       + (j_)*maxm)
#endif


	double c_one = MAGMA_D_ONE;

	magma_int_t nb;
	magma_int_t maxm, minmn, liwork;
	magma_int_t j, lddat;
	magmaFloat_ptr sAT=NULL;
	double *work=NULL; // hybrid
	magma_int_t *siwork=NULL, *sipiv=NULL, *sipivinfo=NULL, *sinfo=NULL; // native

	/* Check arguments */
	*info = 0;
	if (m < 0)
		*info = -1;
	else if (n < 0)
		*info = -2;
	else if (ldda < max(1,m))
		*info = -4;

	if (*info != 0) {
		magma_xerbla( __func__, -(*info) );
		return *info;
	}

	/* Quick return if possible */
	if (m == 0 || n == 0)
		return *info;

	/* Function Body */
	minmn = min( m, n );
	nb    = (mode == MagmaHybrid) ? magma_get_sgetrf_nb( m, n ) : magma_get_sgetrf_native_nb( m, n );

//	printf ("nb=%d\n", nb); 

	magma_queue_t queues[2] = { NULL, NULL };
	magma_device_t cdev;
	magma_getdevice( &cdev );
	magma_queue_create( cdev, &queues[0] );
	magma_queue_create( cdev, &queues[1] );

	magma_event_t events[3] = { NULL, NULL, NULL };
	magma_event_create_untimed( &events[0] );
	magma_event_create_untimed( &events[1] );
	magma_event_create_untimed( &events[2] );



	if (mode == MagmaNative) {
		liwork = m + minmn + 1;
		if (MAGMA_SUCCESS != magma_imalloc(&siwork, liwork)) {
			*info = MAGMA_ERR_DEVICE_ALLOC;
			//	goto cleanup;
		}
		else {
			sipivinfo = siwork;     // dipivinfo size = m
			sipiv = sipivinfo + m;  // dipiv size = minmn
			sinfo = sipiv + minmn;  // dinfo size = 1
			magma_memset_async( sinfo, 0, sizeof(magma_int_t), queues[0] );
		}
	}


	//   nb=100000;
	//
	for (j = 0; j < minmn; j += nb) {
		magma_int_t ib = min(nb, minmn - j);
		magma_sgetrf_recpanel_nopiv_native(
			ib, ib, sA(j, j), ldda, sipiv + j, sipivinfo, sinfo, j, queues[0], queues[1]);
		magma_event_record( events[0], queues[0] ); // ev_diag

		magma_int_t rem_m = m - (j + ib);
		magma_int_t rem_n = n - (j + ib);

		if (rem_m > 0) {
			magma_strsm( MagmaRight, MagmaUpper, MagmaNoTrans, MagmaNonUnit,
			             rem_m, ib, c_one, sA(j, j), ldda,
			             sA(j + ib, j), ldda, queues[0] );
			magma_event_record( events[2], queues[0] ); // ev_l
		}

		if (rem_n > 0) {
			magma_queue_wait_event( queues[1], events[0] );
			magma_strsm( MagmaLeft, MagmaLower, MagmaNoTrans, MagmaUnit,
			             ib, rem_n, c_one, sA(j, j), ldda,
			             sA(j, j + ib), ldda, queues[1] );
			magma_event_record( events[1], queues[1] ); // ev_u
		}

		if (rem_m > 0 && rem_n > 0) {
			magma_int_t next_ib = min(nb, minmn - (j + ib));
			magma_int_t rest_n  = rem_n - next_ib;

			// Lookahead panel GEMM on queues[0] (waits on ev_u)
			magma_queue_wait_event( queues[0], events[1] );
			magma_sgemm( MagmaNoTrans, MagmaNoTrans,
			             rem_m, next_ib, ib,
			             -1.0f, sA(j + ib, j), ldda,
			                    sA(j, j + ib), ldda,
			              1.0f, sA(j + ib, j + ib), ldda, queues[0] );

			// Trailing GEMM on queues[1] (waits on ev_l)
			if (rest_n > 0) {
				magma_queue_wait_event( queues[1], events[2] );
				magma_sgemm( MagmaNoTrans, MagmaNoTrans,
				             rem_m, rest_n, ib,
				             -1.0f, sA(j + ib, j), ldda,
				                    sA(j, j + ib + next_ib), ldda,
				              1.0f, sA(j + ib, j + ib + next_ib), ldda, queues[1] );
			}
		}
	}

	magma_queue_sync( queues[0] );
	magma_queue_sync( queues[1] );

	MAGMA_UNUSED(maxm);
	MAGMA_UNUSED(lddat);
	magma_event_destroy( events[0] );
	magma_event_destroy( events[1] );
	magma_event_destroy( events[2] );
	magma_queue_destroy( queues[0] );
	magma_queue_destroy( queues[1] );

		if (m != n && sAT != NULL) {
			magma_free( sAT );
		}

		if (mode == MagmaHybrid) {
			magma_free_pinned( work );
		}
		else {
			magma_free( siwork );
		}

		return *info;
	} /* magma_dgetrf_gpu */

	/***************************************************************************//**
										       magma_dgetrf_gpu_expert with mode = MagmaHybrid.
										       Computation is hybrid, part on CPU (panels), part on GPU (matrix updates).
										       @see magma_dgetrf_gpu_expert
										       @ingroup magma_getrf
										      *******************************************************************************/
		/***************************************************************************//**
										       magma_dgetrf_gpu_expert with mode = MagmaNative.
										       Computation is done only on the GPU, not on the CPU.
										       @see magma_dgetrf_gpu_expert
										       @ingroup magma_getrf
										      *******************************************************************************/
	extern "C" magma_int_t
		magma_sgetrf_nopiv_native(
				magma_int_t m, magma_int_t n,
				magmaFloat_ptr sA, magma_int_t ldda,
				magma_int_t *info )
		{
			magma_sgetrf_nopiv_native_expert(m, n, sA, ldda, info, MagmaNative);
			return *info;
		} /* magma_dgetrf_native */
