//This is a fully half version


/*
   -- MAGMA (version 2.5.4) --
   Univ. of Tennessee, Knoxville
   Univ. of California, Berkeley
   Univ. of Colorado, Denver
   @date October 2020

   @author Stan Tomov
   @author Mark Gates
   @author Nima Sahraneshinsamani
   @note   FP16 full-half native LU adaptation developed under the supervision
           and with conceptual contributions from Prof. José R. Herrero.


*/
#include "magma_internal.h"
#include <cstdio>
/***************************************************************************//**
									       Purpose
									       -------i
									       This version is providing the pivot list from the half pf and saving theist as a csv file. 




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

									       @param[in]
									       mode    magma_mode_t
									       -     = MagmaNative:  Factorize dA using GPU only mode.
									       -     = MagmaHybrid:  Factorize dA using Hybrid (CPU/GPU) mode.

									       @ingroup magma_getrf
									      *******************************************************************************/
	extern "C" magma_int_t
magma_dhgetrf_gpu_expert(
		magma_int_t m, magma_int_t n,
		magmaDouble_ptr dA, magma_int_t ldda,
		magma_int_t *ipiv,
		magma_int_t *info, magma_mode_t mode)
{


#ifdef HAVE_clBLAS
#define  dA(i_, j_) dA,  (dA_offset  + (i_)       + (j_)*ldda)
#define  dAH(i_, j_) dAH,  (dA_offset  + (i_)       + (j_)*ldda)
#define dAT(i_, j_) dAT, (dAT_offset + (i_)*lddat + (j_))
#define dATH(i_, j_) dATH, (dAT_offset + (i_)*lddat + (j_))
#define dAP(i_, j_) dAP, (             (i_)          + (j_)*maxm)
#define dAPH(i_, j_) dAPH, (             (i_)          + (j_)*maxm)
#else
#define  dA(i_, j_) (dA  + (i_)       + (j_)*ldda)
#define  dAH(i_, j_) (dAH  + (i_)       + (j_)*ldda)
#define dAT(i_, j_) (dAT + (i_)*lddat + (j_))
#define dATH(i_, j_) (dATH + (i_)*lddat + (j_))
#define dAP(i_, j_) (dAP + (i_)       + (j_)*maxm)
#define dAPH(i_, j_) (dAPH + (i_)       + (j_)*maxm)
#endif

	cublasGemmAlgo_t ALGO = CUBLAS_GEMM_DEFAULT;//CUBLAS_GEMM_DFALT_TENSOR_OP;
//cublasGemmAlgo_t ALGO = CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION;
	const half h_neg_one = __float2half(MAGMA_S_NEG_ONE);
	const half h_one     = __float2half(MAGMA_S_ONE);

	double c_one     = MAGMA_D_ONE;

	magma_int_t nb;
	magma_int_t maxm, maxn, minmn, liwork;
	magma_int_t j, jb, rows, lddat;
	magma_int_t *diwork=NULL, *dipiv=NULL, *dipivinfo=NULL, *dinfo=NULL; // native

	magmaHalf_ptr dATH=NULL, dAPH=NULL, dAH=NULL;
	magmaHalf_ptr d_dinvA_q0=NULL, dX_q0=NULL, d_dinvA_q1=NULL, dX_q1=NULL;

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
	nb    =   (mode == MagmaHybrid) ? magma_get_dgetrf_nb( m, n ) : magma_get_dgetrf_native_nb( m, n );

	magma_queue_t queues[3] = { NULL, NULL, NULL };
	magma_device_t cdev;
	magma_getdevice( &cdev );
	magma_queue_create( cdev, &queues[0] );
	magma_queue_create( cdev, &queues[1] );
	magma_queue_create( cdev, &queues[2] );

	magma_event_t events[2] = { NULL, NULL };
	magma_event_create_untimed( &events[0] );
	magma_event_create_untimed( &events[1] );

	{
		magma_int_t dinvA_len = magma_roundup( nb, 128 ) * 128;
		magma_int_t size_x_q0 = magma_roundup( nb, 32 ) * nb;
		magma_int_t size_x_q1 = magma_roundup( n,  32 ) * nb;
		if (MAGMA_SUCCESS != magma_malloc((void**) &d_dinvA_q0, dinvA_len * sizeof(magmaHalf)) ||
		    MAGMA_SUCCESS != magma_malloc((void**) &dX_q0,      size_x_q0 * sizeof(magmaHalf)) ||
		    MAGMA_SUCCESS != magma_malloc((void**) &d_dinvA_q1, dinvA_len * sizeof(magmaHalf)) ||
		    MAGMA_SUCCESS != magma_malloc((void**) &dX_q1,      size_x_q1 * sizeof(magmaHalf))) {
			*info = MAGMA_ERR_DEVICE_ALLOC;
			goto cleanup;
		}
	}

	if (mode == MagmaNative) {
		liwork = m + minmn + 1;
		if (MAGMA_SUCCESS != magma_imalloc(&diwork, liwork)) {
			*info = MAGMA_ERR_DEVICE_ALLOC;
			goto cleanup;
		}
		else {
			dipivinfo = diwork;     // dipivinfo size = m
			dipiv = dipivinfo + m;  // dipiv size = minmn
			dinfo = dipiv + minmn;  // dinfo size = 1
			magma_memset_async( dinfo, 0, sizeof(magma_int_t), queues[0] );
		}
	}

	if (MAGMA_SUCCESS != magma_malloc( (void**)&dAH, ldda*n*sizeof(magmaHalf) )) {
		*info = MAGMA_ERR_DEVICE_ALLOC;
		goto cleanup;
	}

	//MEM Alloc Done!
	magmablas_convert_dp2hp(m, n, dA(0,0), ldda, dAH, ldda, queues[0]);
	magma_queue_sync( queues[0] ); 
	/*	printf("Lets test the input\n");

		printf("Original\n");
		magma_dprint_gpu (m, n, dA(0,0), ldda, queues[1]);

		magmablas_convert_hp2dp(m, n, dAH, ldda, dA(0,0), ldda, queues[1]);
		magma_queue_sync( queues[1] ); 
		printf("converted\n");
		magma_dprint_gpu (m, n, dA(0,0), ldda, queues[1]);
		*/



	if(0){

	}
	else {
		/* Use blocked code. */
		maxm = magma_roundup( m, 32 );
		maxn = magma_roundup( n, 32 );

//		if (MAGMA_SUCCESS != magma_dmalloc( &dAP, nb*maxm )) {
//			*info = MAGMA_ERR_DEVICE_ALLOC;
//			goto cleanup;
//		}

		if (MAGMA_SUCCESS != magma_malloc( (void**)&dAPH,  nb*maxm *sizeof(magmaHalf) )){
			*info = MAGMA_ERR_DEVICE_ALLOC;
			goto cleanup;
		}


		// square matrices can be done in place;
		// rectangular requires copy to transpose
		if ( m == n ) {
			dATH = dAH;
			lddat = ldda;
			//			printf("m=%d\nlddat=%d\n", m, lddat); 

			//			magmablas_dtranspose_inplace( m, dAT(0,0), lddat, queues[0] );
			magmablas_htranspose_inplace( m, dATH(0,0), lddat, queues[0] );

			//			magmablas_convert_hp2dp(m, n, dAH, ldda, dA(0,0), ldda, queues[0]);
			magma_queue_sync( queues[0] ); 
			//			printf("transposed\n");
			//			magma_dprint_gpu (m, n, dA(0,0), ldda, queues[0]);


		}
		else {
			lddat = maxn;  // N-by-M
			//if (MAGMA_SUCCESS != magma_dmalloc( &dAT, lddat*maxm )) {
			if (MAGMA_SUCCESS != magma_malloc( (void**)&dATH,  lddat*maxm *sizeof(magmaHalf) ) ) {
				*info = MAGMA_ERR_DEVICE_ALLOC;
				goto cleanup;
			}
			//			magmablas_dtranspose( m, n, dA(0,0), ldda, dAT(0,0), lddat, queues[0] );
			magmablas_htranspose( m, n, dAH(0,0), ldda, dATH(0,0), lddat, queues[0] );
		}
		magma_queue_sync( queues[0] );  // finish transpose

		cublasSetMathMode(queues[1]->cublas_handle(), CUBLAS_TENSOR_OP_MATH);

		//		printf("Line 238\n");
		//		printf("j=%d\n minmn-nb=%d\n", j, minmn-nb);
		magma_int_t dinvA_len = magma_roundup( nb, 128 ) * 128;

		for( j=0; j < minmn-nb; j += nb ) {
			// get j-th panel from device
			magmablas_htranspose( nb, m-j, dATH(j,j), lddat, dAPH(0,0), maxm, queues[1] );
			magma_event_record( events[0], queues[1] );

			if ( j > 0 ) {
				magmablas_htrsm_work( MagmaRight, MagmaUpper, MagmaNoTrans, MagmaUnit,
						n-(j+nb), nb,
						c_one, dATH(j-nb, j-nb), lddat,
						dATH(j-nb, j+nb), lddat,
						dX_q1, magma_roundup(n-(j+nb), 32), 1,
						d_dinvA_q1, dinvA_len, queues[1] );

				cublasGemmEx( queues[1]->cublas_handle(),cublas_trans_const( MagmaNoTrans ), cublas_trans_const( MagmaNoTrans ),
						int(n-(j+nb)), int(m-j), int(nb),
						&h_neg_one, dATH(j-nb, j+nb), CUDA_R_16F, int(lddat),
						dATH(j,    j-nb), CUDA_R_16F, int(lddat), 
						&h_one, dATH(j,    j+nb), CUDA_R_16F, int(lddat),
						CUDA_R_16F, ALGO);
			}

			rows = m - j;
			if (mode == MagmaHybrid) {

			}
			else {

				magma_queue_wait_event( queues[0], events[0] );
				magma_hgetrf_recpanel_work_native( rows, nb, dAPH(0,0), maxm, dipiv+j, dipivinfo, dinfo, j, d_dinvA_q0, dX_q0, queues[0], queues[2]);
				adjust_ipiv( dipiv+j, nb, j, queues[0]);


#ifdef SWP_CHUNK
				magma_igetvector_async( nb, dipiv+j, 1, ipiv+j, 1, queues[0] );
				magma_queue_sync( queues[0] ); 
				magmablas_hlaswp( n, dATH(0,0), lddat, j + 1, j + nb, ipiv, 1, queues[1] );
#else
				magma_event_record( events[1], queues[0] );
				magma_queue_wait_event( queues[1], events[1] );
				magma_hlaswp_columnserial(n, dATH(0,0), lddat, j + 1, j + nb, dipiv, queues[1]);
#endif

			}

			magmablas_htranspose( m-j, nb, dAPH(0,0), maxm, dATH(j,j), lddat, queues[1] );

			// do the small non-parallel computations (next panel update)
			if ( j + nb < minmn - nb ) {

				magmablas_htrsm_work( MagmaRight, MagmaUpper, MagmaNoTrans, MagmaUnit,
						nb, nb,
						c_one, dATH(j, j   ), lddat,
						dATH(j, j+nb), lddat,
						dX_q1, magma_roundup(nb, 32), 1,
						d_dinvA_q1, dinvA_len, queues[1] );


				cublasGemmEx( queues[1]->cublas_handle(),cublas_trans_const( MagmaNoTrans ), cublas_trans_const( MagmaNoTrans ),
						int(nb), int(m-(j+nb)), int(nb),
						&h_neg_one, dATH(j,    j+nb), CUDA_R_16F, int(lddat),
						dATH(j+nb, j   ), CUDA_R_16F, int(lddat), 
						&h_one, dATH(j+nb, j+nb), CUDA_R_16F, int(lddat),
						CUDA_R_16F, ALGO);

			}
			else {
				magmablas_htrsm_work( MagmaRight, MagmaUpper, MagmaNoTrans, MagmaUnit,
						n-(j+nb), nb,
						c_one, dATH(j, j   ), lddat,
						dATH(j, j+nb), lddat,
						dX_q1, magma_roundup(n-(j+nb), 32), 1,
						d_dinvA_q1, dinvA_len, queues[1] );

				cublasSetMathMode(queues[1]->cublas_handle(), CUBLAS_TENSOR_OP_MATH);
				cublasGemmEx( queues[1]->cublas_handle(),cublas_trans_const( MagmaNoTrans ), cublas_trans_const( MagmaNoTrans ),
						int( n-(j+nb)), int( m-(j+nb)), int(nb),
						&h_neg_one, dATH(j,    j+nb), CUDA_R_16F, int(lddat),
						dATH(j+nb, j   ), CUDA_R_16F, int(lddat), 
						&h_one, dATH(j+nb, j+nb), CUDA_R_16F, int(lddat),
						CUBLAS_COMPUTE_16F_PEDANTIC, ALGO);
			}
		}

		jb = min( m-j, n-j );
		if ( jb > 0 ) {
			rows = m - j;

			magmablas_htranspose( jb, rows, dATH(j,j), lddat, dAPH(0,0), maxm, queues[1] );


				magma_hgetrf_recpanel_work_native( rows, jb, dAPH(0,0), maxm, dipiv+j, dipivinfo, dinfo, j, d_dinvA_q0, dX_q0, queues[1], queues[2]);

//				magma_queue_sync( queues[0] );
//				magma_queue_sync( queues[1] );
				

				adjust_ipiv( dipiv+j, jb, j, queues[1]);
#ifdef SWP_CHUNK
				magma_igetvector( jb, dipiv+j, 1, ipiv+j, 1, queues[1] );
				magmablas_hlaswp( n, dATH(0,0), lddat, j + 1, j + jb, ipiv, 1, queues[1] );
#else
				magma_hlaswp_columnserial(n, dATH(0,0), lddat, j + 1, j + jb, dipiv, queues[1]);
#endif

//magma_queue_sync( queues[1] );


			magmablas_htranspose( rows, jb, dAPH(0,0), maxm, dATH(j,j), lddat, queues[1] );

			//			printf("Trsm\n");
			//			magmablas_htrsm( MagmaRight, MagmaUpper, MagmaNoTrans, MagmaUnit,
			//					n-j-jb, jb,
			//					c_one, dATH(j,j),    lddat,
			//					dATH(j,j+jb), lddat, queues[1] );

		}

		if (mode == MagmaNative) {
//			magma_igetvector( 1, dinfo, 1, info, 1, queues[0] );
			// copy the pivot vector to the CPU
#ifndef SWP_CHUNK
			magma_igetvector(minmn, dipiv, 1, ipiv, 1, queues[1] );
#endif
		}

		// undo transpose
		if ( m == n ) {
			magmablas_htranspose_inplace( m, dATH(0,0), lddat, queues[1] );
		}
		else {
			magmablas_htranspose( n, m, dATH(0,0), lddat, dAH(0,0), ldda, queues[1] );
		}
		}

		magmablas_convert_hp2dp(m, n, dAH, ldda, dA(0,0), ldda, queues[1]);
		magma_queue_sync( queues[1] ); 
		//		printf("Final\n");
		//		magma_dprint_gpu (m, n, dA(0,0), ldda, queues[0]);


		//Convert final result to Double
		//	magmablas_convert_dp2hp(m, n, dA(0,0), maxm, dAH, maxm, queues[1]);



		//
//		printf("final\n"); 
//		   magma_queue_sync( queues[1] ); 
//		   magma_dprint_gpu (n, m, dA(0,0), ldda, queues[1]);

//		   for (int i=0; i<m; i++)
//			   printf("ipiv[%d]=%d\n", i, ipiv[i]);
		//

		/*    
		      FILE *fpt;

		      fpt = fopen("h_plist.csv", "w+");
		      for (int ipr=0; ipr<n; ipr++){
		      fprintf(fpt,"%d, %d\n", ipr+1, hplist[ipr]);
		      }
		      fclose(fpt);

		      fpt = fopen("s_plist.csv", "w+");
		      for (int ipr=0; ipr<n; ipr++){
		      fprintf(fpt,"%d, %d\n", ipr+1, ipiv[ipr]);
		      }
		      fclose(fpt);
		      */


		/*	FILE *fpt;

			fpt = fopen("h16_plist.csv", "w+");
			for (int ipr=0; ipr<n; ipr++){
			fprintf(fpt,"%d, %d\n", ipr+1, ipiv[ipr]);
			}
			fclose(fpt);
			*/

		//dp	printf("final dA\n");
		//dp	magma_dprint_gpu (m, n, dA(0,0), ldda, queues[1]); 

cleanup:
		magma_event_destroy( events[0] );
		magma_event_destroy( events[1] );
		if (queues[0] != NULL) magma_queue_destroy( queues[0] );
		if (queues[1] != NULL) magma_queue_destroy( queues[1] );
		if (queues[2] != NULL) magma_queue_destroy( queues[2] );

		magma_free( d_dinvA_q0 );
		magma_free( dX_q0 );
		magma_free( d_dinvA_q1 );
		magma_free( dX_q1 );
		magma_free( dAPH );
		if (dATH != NULL && dATH != dAH) {
			magma_free( dATH );
		}
		magma_free( dAH );
		magma_free( diwork );

		return *info;
	} /* magma_dgetrf_gpu */

	/***************************************************************************//**
										       magma_dgetrf_gpu_expert with mode = MagmaHybrid.
										       Computation is hybrid, part on CPU (panels), part on GPU (matrix updates).
										       @see magma_dgetrf_gpu_expert
										       @ingroup magma_getrf
	//									      *******************************************************************************/
	//	extern "C" magma_int_t
	//magma_dgetrf_lmix_gpu(
	//		magma_int_t m, magma_int_t n,
	//		magmaDouble_ptr dA, magma_int_t ldda,
	//		magma_int_t *ipiv,
	//		magma_int_t *info )
	//{
	//	magma_dgetrf_lmix_gpu_expert(m, n, dA, ldda, ipiv, info, MagmaHybrid);
	//	return *info;
	//} /* magma_dgetrf_gpu */

	/***************************************************************************//**
										       magma_dgetrf_gpu_expert with mode = MagmaNative.
										       Computation is done only on the GPU, not on the CPU.
										       @see magma_dgetrf_gpu_expert
										       @ingroup magma_getrf
										      *******************************************************************************/
	extern "C" magma_int_t
		magma_dhgetrf_native(
				magma_int_t m, magma_int_t n,
				magmaDouble_ptr dA, magma_int_t ldda,
				magma_int_t *ipiv,
				magma_int_t *info )
		{
			//	printf("\Start of Expert mode HGETRF\n"); 
			magma_dhgetrf_gpu_expert(m, n, dA, ldda, ipiv, info, MagmaNative);
			return *info;
		} /* magma_dgetrf_native */
