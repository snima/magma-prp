/*
   -- MAGMA (version 2.5.4) --
   Univ. of Tennessee, Knoxville
   Univ. of California, Berkeley
   Univ. of Colorado, Denver
   @date October 2020

   @author Azzam Haidar
   @author Tingxing Dong

   */
#include "magma_internal.h"

#define sA(i, j)  (sA + (i) + (j)*ldda)
#define PARSWAP
/***************************************************************************//**
									       Purpose
									       -------
									       This is an modified version. Non PIVOTING version.
									       This is an internal routine.

									       DGETRF_PANEL computes an LU factorization of a general M-by-N matrix A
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
									       The number of rows the matrix A.  M >= 0.

									       @param[in]
									       n       INTEGER
									       The number of columns the matrix A.  N >= 0.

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

									       @ingroup magma_getrf_batched
									      *******************************************************************************/
	extern "C" magma_int_t
magma_sgetrf_recpanel_nopiv_native(
		magma_int_t m, magma_int_t n,    
		magmaFloat_ptr sA, magma_int_t ldda,
		magma_int_t* sipiv, magma_int_t* sipivinfo,
		magma_int_t *sinfo, magma_int_t gbstep, 
		magma_queue_t queue, magma_queue_t update_queue)
{

//	    printf("Inside of Recpanel\n"); 
	magma_int_t recpnb = 32;
	if (m == 0 || n == 0) {
		return 0;
	}

	magma_int_t panel_nb = n;

//1	printf("init panel_nb=%d\t recpnb=%d\n\n", panel_nb, recpnb);

//	printf("recpnb=%d\n", recpnb);
	if (panel_nb <= recpnb) {
//			    printf ("work on complet with m=%d\t n=%d\n", m, n);

		magma_sgetf2_nopiv_native(m, n, sA, ldda, sipiv, sipivinfo, sinfo, gbstep, queue, update_queue);

		return 0;
	}
	else {
		//18
	//	printf("work on a part\n");

		// split A over two [A A2]
		// panel on A1, update on A2 then panel on A1    
		magma_int_t n1 = n/2;
		magma_int_t n2 = n-n1;

		// panel on A1
//		 magma_dgetrf_recpanel_native_nvp(m, n1, dA(0,0), ldda, dipiv, dipivinfo, dinfo, gbstep, queue, update_queue);

		magma_sgetrf_recpanel_nopiv_native(n1, n1, sA(0,0), ldda, sipiv, sipivinfo, sinfo, gbstep, queue, update_queue);

		//18	printf ("A1\n");

		// added part
		//
		magma_strsm( MagmaRight, MagmaUpper, MagmaNoTrans, MagmaNonUnit,
				m-n1, n1, MAGMA_S_ONE,
				sA(0, 0), ldda,
				sA(n1,0), ldda, queue );

//		magma_queue_sync( queue );
		//
		//
		magma_strsm( MagmaLeft, MagmaLower, MagmaNoTrans, MagmaUnit, 
				n1, n2, MAGMA_S_ONE, 
				sA(0, 0), ldda, 
				sA(0,n1), ldda, queue );
		
		magma_sgemm( MagmaNoTrans, MagmaNoTrans, 
				m-n1, n2, n1, 
				MAGMA_S_NEG_ONE, sA(n1,  0), ldda, 
				sA(0 , n1), ldda, 
				MAGMA_S_ONE,     sA(n1, n1), ldda, queue );

		// panel on A2
		magma_sgetrf_recpanel_nopiv_native(m-n1, n2, sA(n1,n1), ldda, sipiv+n1, sipivinfo+n1, sinfo, n1, queue, update_queue);


		//18	printf("A2\n");

	}

	//18    printf("end of rec\n");
	return 0;
}
