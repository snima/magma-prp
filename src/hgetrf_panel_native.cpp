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
#include <cuda_fp16.h>

#include <cuda_runtime_api.h>
#include <cuda.h>



#define dA(i, j)  (dA + (i) + (j)*ldda)
#define PARSWAP

cublasMath_t mode;
cublasStatus_t cuerr;
cublasGemmAlgo_t ALGO = CUBLAS_GEMM_DFALT_TENSOR_OP;


/***************************************************************************//**
									       Purpose
									       -------
									       This is an internal routine.

									       SGETRF_PANEL computes an LU factorization of a general M-by-N matrix A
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
									       dA      A REAL array on the GPU, dimension (LDDA,N).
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
magma_hgetrf_recpanel_native(
		magma_int_t m, magma_int_t n,    
		magmaHalf_ptr dA, magma_int_t ldda,
		magma_int_t* dipiv, magma_int_t* dipivinfo,
		magma_int_t *dinfo, magma_int_t gbstep, 
		magma_queue_t queue, magma_queue_t update_queue)
{


	//	half *h_neg_one;	//	 = MAGMA_S_NEG_ONE;
	//	half *h_one;	//     = MAGMA_S_ONE;

	//	cudaMalloc(&h_neg_one, sizeof(half));
	//	cudaMalloc(&h_one, sizeof(half));

//	half h_neg_one = __float2half(-1);//__float2half_rn(MAGMA_S_NEG_ONE);
//	half h_one = __float2half(1);//__float2half_rn(MAGMA_S_ONE);

	const half h_neg_one = __float2half(MAGMA_S_NEG_ONE);
	const half h_one     = __float2half(MAGMA_S_ONE);

	magma_int_t recpnb = 64;
	if (m == 0 || n == 0) {
		return 0;
	}

	magma_int_t panel_nb = n;
	if (panel_nb <= recpnb) {


		//db		printf("m=%d\tn=%d\n", m, n);
		magma_hgetf2_native(m, n, dA, ldda, dipiv, dipivinfo, dinfo, gbstep, queue, update_queue);
//		magma_h_lu_h_mn(m,  n, ldda, dA, dipiv, queue);
//
		
//		magma_queue_sync( queue);
//		magma_queue_sync( update_queue);
//			for (int ip=0; ip<m; ip++)
//				printf("[%d]=%d\n", ip, dipiv[ip]);


		
		/*
		cudaError_t err = cudaGetLastError();

		if ( err != cudaSuccess )
		{
			printf("CUDA Error: %s\n", cudaGetErrorString(err));       

			// Possibly: exit(-1) if program cannot continue....
		}

*/

		return 0;
	}
	else {
		// split A over two [A A2]
		// panel on A1, update on A2 then panel on A1    

		magma_int_t n1 = n/2;
		magma_int_t n2 = n-n1;
		//db		printf("n=%d\tn1=%d\tn2=%d\n",n,n1,n2);

		// panel on A1
		magma_hgetrf_recpanel_native(m, n1, dA(0,0), ldda, dipiv, dipivinfo, dinfo, gbstep, queue, update_queue);

		// update A2

		//#ifdef PARSWAP
		
//4_jan_23		   magma_queue_sync( queue);
//4_jan_23		   magmablas_convert_hp2dp(m, n, dA(0,0), ldda, dbg, m, queue);
//4_jan_23		   magma_queue_sync( queue);
//		   magma_dprint_gpu(m, n, dbg, m, queue);
		   
		//		setup_pivinfo( dipivinfo, dipiv, m, n1, queue);  // setup pivinfo
		//db		magma_queue_sync( queue);
		//db		for (int ip=0; ip<m; ip++)
		//db			printf("[%d]=%d\n", ip, dipiv[ip]);
		//		magma_hlaswp_rowparallel_native( n2, dA(0,n1), ldda, dA(0,n1), ldda, 0, n1, dipivinfo, queue );
		//#else
		//		magma_hlaswp_rowserial_native(n2, dA(0,n1), ldda, 0, n1, dipiv, queue);
		//#endif

#ifdef PARSWAP
		setup_pivinfo( dipivinfo, dipiv, m, n1, queue);  // setup pivinfo
		magma_hlaswp_rowparallel_native( n2, dA(0,n1), ldda, dA(0,n1), ldda, 0, n1, dipivinfo, queue );
#else
		magma_hlaswp_rowserial_native(n2, dA(0,n1), ldda, 0, n1, dipiv, queue);
#endif

		magmablas_htrsm( MagmaLeft, MagmaLower, MagmaNoTrans, MagmaUnit, 
				n1, n2, MAGMA_S_ONE, 
				dA(0, 0), ldda, 
				dA(0,n1), ldda, queue );


		/*
		   magma_queue_sync( queue);
		   magmablas_convert_hp2dp(m, n, dA(0,0), ldda, dbg, m, queue);
		   magma_queue_sync( queue);
		   magma_dprint_gpu(m, n, dbg, m, queue);
		   */

		/*
		   magma_sgemm( MagmaNoTrans, MagmaNoTrans, 
		   m-n1, n2, n1, 
		   MAGMA_S_NEG_ONE, dA(n1,  0), ldda, 
		   dA(0 , n1), ldda, 
		   MAGMA_S_ONE,     dA(n1, n1), ldda, queue );
		   */

//		cuerr = cublasSetMathMode(queue->cublas_handle(), CUBLAS_TENSOR_OP_MATH);

		cublasGemmEx( queue->cublas_handle(), 
				cublas_trans_const( MagmaNoTrans ), cublas_trans_const( MagmaNoTrans ),
				int(m-n1), int(n2), int(n1),
				&h_neg_one, dA(n1, 0), CUDA_R_16F, int(ldda),
				dA(0, n1), CUDA_R_16F, int(ldda),
				&h_one,     dA(n1, n1), CUDA_R_16F, int(ldda),
				CUDA_R_16F, ALGO);


		// panel on A2
		magma_hgetrf_recpanel_native(m-n1, n2, dA(n1,n1), ldda, dipiv+n1, dipivinfo+n1, dinfo, n1, queue, update_queue);

		// swap on the right
#ifdef PARSWAP

		setup_pivinfo( dipivinfo, dipiv+n1, m-n1, n2, queue);  // setup pivinfo

		//db		magma_queue_sync( queue );
		//db		for (int ip=0; ip<m; ip++)
		//db			printf("[[%d]]=%d\n", ip, dipiv[ip]);
#endif

		adjust_ipiv( dipiv+n1, n2, n1, queue);

#ifdef PARSWAP
		magma_hlaswp_rowparallel_native(n1, dA(n1,0), ldda, dA(n1,0), ldda, n1, n, dipivinfo, queue);
#else
		magma_hlaswp_rowserial_native(n1, dA(0,0), ldda, n1, n, dipiv, queue);
#endif
	}
	return 0;
}
