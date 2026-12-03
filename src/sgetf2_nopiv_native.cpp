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

#define dA(i, j)  (dA + (i) + (j)*ldda)
#define PARSWAP

#define sA(i, j)  (sA + (i) + (j)*ldda)
	magma_int_t
magma_sgetf2_nopiv_blocked_native(
		magma_int_t m, magma_int_t n,
		magmaFloat_ptr sA, magma_int_t ldda,
		magma_int_t *sipiv, magma_int_t *sinfo,
		magma_int_t gbstep, magma_queue_t queue)

{


	//	printf("input matrix of dgetf2=\n");

	//	magma_dprint_gpu(m, n, dA, 12, queue);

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

	double c_neg_one = MAGMA_S_NEG_ONE;
	double c_one     = MAGMA_S_ONE;
	magma_int_t nb = 16;//  BATF2_NB;

	magma_int_t min_mn = min(m, n);
	magma_int_t gbj, j, step, ib;

	for( j=0; j < min_mn; j += nb){
		ib =  min(nb, min_mn-j);
/*		printf("nb=%d\n", nb);
		printf("ib=%d\n", ib);
		printf("m=%d\n", m);
		printf("n=%d\n", n);
		printf("min_mn=%d\n", min_mn);
		printf("j=%d\n", j);
*/		
		for (step=0; step < ib; step++) {

			gbj = j+step;
//			printf("gbj=%d\n", gbj);

			if (gbj < m) {

				//				printf("nb=%d\t min_mn=%d\t ib=%d\t step=%d\t ib-step=%d\n",nb, min_mn, ib, step, ib-step);

			//	printf("dscal arg: m-gbj=%d\t ib-step=%d\t gbj=%d\t ldda=%d\t, gbste=%d\t step=%d\n", m-gbj, ib-step, gbj, ldda, gbstep, step);

				arginfo = magma_sscal_sger_native( m-gbj, ib-step, sA(gbj, gbj), ldda, sinfo, gbj, gbstep, queue );

				//			magma_queue_sync( queue );	

				//		magma_dprint_gpu(m-gbj, ib-step, j+dA+step+step*ldda, ldda, queue);

				//			magma_dprint_gpu(5, 5, dA, ldda, queue);

				//	printf ("arginfo=%d\n", arginfo);

				if (arginfo != 0 ) return arginfo;
			}


		}

		if ( (n-j-ib) > 0) {

			//			printf("n-j-ib>0\n");
			//			printf("n=%d\t j=%d\t ib=%d\n", n, j, ib );

			magma_sgetf2trsm_2d_native( ib, n-j-ib,
					sA(j,j   ), ldda,
					sA(j,j+ib), ldda, queue);

			magma_sgemm( MagmaNoTrans, MagmaNoTrans,
					m-(j+ib), n-(j+ib), ib,
					c_neg_one, sA(ib+j, j   ), ldda,
					sA(j   , ib+j), ldda,
					c_one,     sA(ib+j, ib+j), ldda,
					queue);

//			cublasGemmEx( queue->cublas_handle(),
//					cublas_trans_const( MagmaNoTrans ), cublas_trans_const( MagmaNoTrans ),
//					int( m-(j+ib) ), int( n-(j+ib) ), int( ib ),
//					&c_neg_one, sA(ib+j, j   ),               CUDA_R_16F, int(ldda),
//					sA(j   , ib+j),               CUDA_R_16F, int( ldda ),
//					&c_one,     sA(ib+j, ib+j), CUDA_R_16F, int(ldda),
//					CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT);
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
magma_sgetf2_nopiv_native(
		magma_int_t m, magma_int_t n,
		magmaFloat_ptr sA, magma_int_t ldda,
		magma_int_t *sipiv, magma_int_t* sipivinfo,
		magma_int_t *sinfo, magma_int_t gbstep,
		magma_queue_t queue, magma_queue_t update_queue)
{
	magma_sgetf2_nopiv_blocked_native(m, n, sA, ldda, sipiv, sinfo, gbstep, queue);
	return 0;
}
