/*
    -- MAGMA (version 2.10.0) --
       Univ. of Tennessee, Knoxville
       Univ. of California, Berkeley
       Univ. of Colorado, Denver
       @date 2024

       @author Peng Du
       @author Tingxing Dong
       @author Mark Gates
       @author Azzam Haidar
       @author Nima Sahraneshinsamani
       @note   FP16 adaptation developed under the supervision and with
               conceptual contributions from Prof. José R. Herrero.
*/
#include "magma_internal.h"

#define TRTRI_NONBATCHED
#include "htrtri.cuh"  // get NB from htrtri


	extern "C"
void magmablas_htrsm_outofplace(
		magma_side_t side, magma_uplo_t uplo, magma_trans_t transA, magma_diag_t diag,
		magma_int_t m, magma_int_t n,
		float alpha,
		magmaHalf_const_ptr dA, magma_int_t ldda,
		magmaHalf_ptr       dB, magma_int_t lddb,
		magmaHalf_ptr       dX, magma_int_t lddx,
		magma_int_t flag,
		magmaHalf_ptr d_dinvA, magma_int_t dinvA_length,
		magma_queue_t queue )
{
#define dA(i_, j_) (dA + (i_) + (j_)*ldda)
#define dB(i_, j_) (dB + (i_) + (j_)*lddb)
#define dX(i_, j_) (dX + (i_) + (j_)*lddx)
#define d_dinvA(i_) (d_dinvA + (i_)*NB)

//	const float c_neg_one = MAGMA_S_NEG_ONE;
//	const float c_one     = MAGMA_S_ONE;
//	const float c_zero    = MAGMA_S_ZERO;

	const half c_neg_one = __float2half_rn(MAGMA_S_NEG_ONE);
	const half c_one = __float2half_rn(MAGMA_S_ONE);
	const half c_zero    = __float2half_rn(MAGMA_S_ZERO);
	const half h_alpha = __float2half_rn(alpha); 

//	const __half h_neg_one = __float2half(-1.0); //MAGMA_S_NEG_ONE;
//	const __half h_one     = __float2half(1.0); //MAGMA_S_ONE;
//	const __half h_zero    = __float2half(0.0); //MAGMA_S_ZERO;

	magma_int_t i, jb;
	magma_int_t nrowA = (side == MagmaLeft ? m : n);

	magma_int_t min_dinvA_length;
	if ( side == MagmaLeft ) {
		min_dinvA_length = magma_roundup( m, NB )*NB;
	}
	else {
		min_dinvA_length = magma_roundup( n, NB )*NB;
	}

	magma_int_t info = 0;
	if ( side != MagmaLeft && side != MagmaRight ) {
		info = -1;
	} else if ( uplo != MagmaUpper && uplo != MagmaLower ) {
		info = -2;
	} else if ( transA != MagmaNoTrans && transA != MagmaTrans && transA != MagmaConjTrans ) {
		info = -3;
	} else if ( diag != MagmaUnit && diag != MagmaNonUnit ) {
		info = -4;
	} else if (m < 0) {
		info = -5;
	} else if (n < 0) {
		info = -6;
	} else if (dA == NULL) {
		info = -8;
	} else if (ldda < max(1,nrowA)) {
		info = -9;
	} else if (dB == NULL) {
		info = -10;
	} else if (lddb < max(1,m)) {
		info = -11;
	} else if (dX == NULL) {
		info = -12;
	} else if (lddx < max(1,m)) {
		info = -13;
	} else if (d_dinvA == NULL) {
		info = -15;
	} else if (dinvA_length < min_dinvA_length) {
		info = -16;
	}

	if (info != 0) {
		magma_xerbla( __func__, -(info) );
		return;
	}

	// quick return if possible.
	if (m == 0 || n == 0)
		return;

	cublasGemmAlgo_t ALGO = CUBLAS_GEMM_DFALT_TENSOR_OP;
	
	if (side == MagmaLeft) {
		// invert diagonal blocks
		if (flag)
			magmablas_htrtri_diag( uplo, diag, m, dA, ldda, d_dinvA, queue );

		if (transA == MagmaNoTrans) {
			if (uplo == MagmaLower) {
				// left, lower no-transpose
				// handle first block separately with alpha
				jb = min(NB, m);
				//magma_sgemm( MagmaNoTrans, MagmaNoTrans, jb, n, jb, alpha, d_dinvA(0), NB, dB, lddb, c_zero, dX, lddx, queue );

				
				cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( MagmaNoTrans ), cublas_trans_const( MagmaNoTrans ),
							int(jb), int(n), int(jb),
							&h_alpha, d_dinvA(0), CUDA_R_16F, int(NB),
							dB, CUDA_R_16F, int(lddb),
							&c_zero,     dX, CUDA_R_16F, int(lddx),
							CUDA_R_16F, ALGO);
				if (NB < m) {
					//magma_sgemm( MagmaNoTrans, MagmaNoTrans, m-NB, n, NB, c_neg_one, dA(NB,0), ldda, dX, lddx, alpha, dB(NB,0), lddb, queue );
					cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( MagmaNoTrans ), cublas_trans_const( MagmaNoTrans ),
							int(m-NB), int(n), int(NB),
							&c_neg_one, dA(NB,0), CUDA_R_16F, int(ldda),
							dX, CUDA_R_16F, int(lddx),
							&h_alpha,     dB(NB,0), CUDA_R_16F, int(lddb),
							CUDA_R_16F, ALGO);

					// remaining blocks
					for( i=NB; i < m; i += NB ) {
						jb = min(m-i, NB);
					//	magma_sgemm( MagmaNoTrans, MagmaNoTrans, jb, n, jb, c_one, d_dinvA(i), NB, dB(i,0), lddb, c_zero, dX(i,0), lddx, queue );
						cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( MagmaNoTrans ), cublas_trans_const( MagmaNoTrans ),
							int(jb), int(n), int(jb),
							&c_one, d_dinvA(i), CUDA_R_16F, int(NB),
							dB(i,0), CUDA_R_16F, int(lddb),
							&c_zero,     dX(i,0), CUDA_R_16F, int(lddx),
							CUDA_R_16F, ALGO);

						if (i+NB >= m)
							break;
					//	magma_sgemm( MagmaNoTrans, MagmaNoTrans, m-i-NB, n, NB, c_neg_one, dA(i+NB,i), ldda, dX(i,0), lddx, c_one, dB(i+NB,0), lddb, queue );
						cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( MagmaNoTrans ), cublas_trans_const( MagmaNoTrans ),
							int(m-i-NB), int(n), int(NB),
							&c_neg_one, dA(i+NB,i), CUDA_R_16F, int(ldda),
							dX(i,0), CUDA_R_16F, int(lddx),
							&c_one,     dB(i+NB,0), CUDA_R_16F, int(lddb),
							CUDA_R_16F, ALGO);
					}
				}
			}
			else {
				// left, upper no-transpose
				// handle first block separately with alpha
				jb = (m % NB == 0) ? NB : (m % NB);
				i = m-jb;
				//magma_sgemm( MagmaNoTrans, MagmaNoTrans, jb, n, jb, alpha, d_dinvA(i), NB, dB(i,0), lddb, c_zero, dX(i,0), lddx, queue );
				cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( MagmaNoTrans ), cublas_trans_const( MagmaNoTrans ),
							int(jb), int(n), int(jb),
							&h_alpha, d_dinvA(i), CUDA_R_16F, int(NB),
							dB(i,0), CUDA_R_16F, int(lddb),
							&c_zero,    dX(i,0), CUDA_R_16F, int(lddx),
							CUDA_R_16F, ALGO);
				if (i-NB >= 0) {
				//	magma_sgemm( MagmaNoTrans, MagmaNoTrans, i, n, jb, c_neg_one, dA(0,i), ldda, dX(i,0), lddx, alpha, dB, lddb, queue );
					cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( MagmaNoTrans ), cublas_trans_const( MagmaNoTrans ),
							int(i), int(n), int(jb),
							&c_neg_one, dA(0,i), CUDA_R_16F, int(ldda),
							dX(i,0), CUDA_R_16F, int(lddx),
							&h_alpha,     dB, CUDA_R_16F, int(lddb),
							CUDA_R_16F, ALGO);
					// remaining blocks
					for( i=m-jb-NB; i >= 0; i -= NB ) {
					//	magma_sgemm( MagmaNoTrans, MagmaNoTrans, NB, n, NB, c_one, d_dinvA(i), NB, dB(i,0), lddb, c_zero, dX(i,0), lddx, queue );
						cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( MagmaNoTrans ), cublas_trans_const( MagmaNoTrans ),
							int(NB), int(n), int(NB),
							&c_one, d_dinvA(i), CUDA_R_16F, int(NB),
							dB(i,0), CUDA_R_16F, int(lddb),
							&c_zero,     dX(i,0), CUDA_R_16F, int(lddx),
							CUDA_R_16F, ALGO);
						if (i-NB < 0)
							break;
					//	magma_sgemm( MagmaNoTrans, MagmaNoTrans, i, n, NB, c_neg_one, dA(0,i), ldda, dX(i,0), lddx, c_one, dB, lddb, queue );
						cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( MagmaNoTrans ), cublas_trans_const( MagmaNoTrans ),
							int(i), int(n), int(NB),
							&c_neg_one, dA(0,i), CUDA_R_16F, int(ldda),
							dX(i,0), CUDA_R_16F, int(lddx),
							&c_one,     dB, CUDA_R_16F, int(lddb),
							CUDA_R_16F, ALGO);
					}
				}
			}
		}
		else {  // transA == MagmaTrans || transA == MagmaConjTrans
			if (uplo == MagmaLower) {
				// left, lower transpose
				// handle first block separately with alpha
				jb = (m % NB == 0) ? NB : (m % NB);
				i = m-jb;
				//magma_sgemm( transA, MagmaNoTrans, jb, n, jb, alpha, d_dinvA(i), NB, dB(i,0), lddb, c_zero, dX(i,0), lddx, queue );
				cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( transA ), cublas_trans_const( MagmaNoTrans ),
							int(jb), int(n), int(jb),
							&h_alpha, d_dinvA(i), CUDA_R_16F, int(NB),
							dB(i,0), CUDA_R_16F, int(lddb),
							&c_zero, dX(i,0), CUDA_R_16F, int(lddx),
							CUDA_R_16F, ALGO);
				if (i-NB >= 0) {
				//	magma_sgemm( transA, MagmaNoTrans, i, n, jb, c_neg_one, dA(i,0), ldda, dX(i,0), lddx, alpha, dB, lddb, queue );
					cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( transA ), cublas_trans_const( MagmaNoTrans ),
							int(i), int(n), int(jb),
							&c_neg_one, dA(i,0), CUDA_R_16F, int(ldda),
							dX(i,0), CUDA_R_16F, int(lddx),
							&h_alpha,     dB, CUDA_R_16F, int(lddb),
							CUDA_R_16F, ALGO);
					// remaining blocks
					for( i=m-jb-NB; i >= 0; i -= NB ) {
					//	magma_sgemm( transA, MagmaNoTrans, NB, n, NB, c_one, d_dinvA(i), NB, dB(i,0), lddb, c_zero, dX(i,0), lddx, queue );
						cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( transA ), cublas_trans_const( MagmaNoTrans ),
							int(NB), int(n), int(NB),
							&c_one, d_dinvA(i), CUDA_R_16F, int(NB),
							dB(i,0), CUDA_R_16F, int(lddb),
							&c_zero, dX(i,0), CUDA_R_16F, int(lddx),
							CUDA_R_16F, ALGO);
						if (i-NB < 0)
							break;
					//	magma_sgemm( transA, MagmaNoTrans, i, n, NB, c_neg_one, dA(i,0), ldda, dX(i,0), lddx, c_one, dB, lddb, queue );
						cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( transA ), cublas_trans_const( MagmaNoTrans ),
							int(i), int(n), int(NB),
							&c_neg_one, dA(i,0), CUDA_R_16F, int(ldda),
							dX(i,0), CUDA_R_16F, int(lddx),
							&c_one,     dB, CUDA_R_16F, int(lddb),
							CUDA_R_16F, ALGO);
					}
				}
			}
			else {
				// left, upper transpose
				// handle first block separately with alpha
				jb = min(NB, m);
				//magma_sgemm( transA, MagmaNoTrans, jb, n, jb, alpha, d_dinvA(0), NB, dB, lddb, c_zero, dX, lddx, queue );
				cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( transA ), cublas_trans_const( MagmaNoTrans ),
							int(jb), int(n), int(jb),
							&h_alpha, d_dinvA(0), CUDA_R_16F, int(NB),
							dB, CUDA_R_16F, int(lddb),
							&c_zero,     dX, CUDA_R_16F, int(lddx),
							CUDA_R_16F, ALGO);
				if (NB < m) {
				//	magma_sgemm( transA, MagmaNoTrans, m-NB, n, NB, c_neg_one, dA(0,NB), ldda, dX, lddx, alpha, dB(NB,0), lddb, queue );
					cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( transA ), cublas_trans_const( MagmaNoTrans ),
							int(m-NB), int(n), int(NB),
							&c_neg_one, dA(0, NB), CUDA_R_16F, int(ldda),
							dX, CUDA_R_16F, int(lddx),
							&h_alpha,     dB(NB,0), CUDA_R_16F, int(lddb),
							CUDA_R_16F, ALGO);
					// remaining blocks
					for( i=NB; i < m; i += NB ) {
						jb = min(m-i, NB);
						//magma_sgemm( transA, MagmaNoTrans, jb, n, jb, c_one, d_dinvA(i), NB, dB(i,0), lddb, c_zero, dX(i,0), lddx, queue );
						cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( transA ), cublas_trans_const( MagmaNoTrans ),
							int(jb), int(n), int(jb),
							&c_one, d_dinvA(i), CUDA_R_16F, int(NB),
							dB(i,0), CUDA_R_16F, int(lddb),
							&c_zero,     dX(i,0), CUDA_R_16F, int(lddx),
							CUDA_R_16F, ALGO);
						if (i+NB >= m)
							break;
	//					magma_sgemm( transA, MagmaNoTrans, m-i-NB, n, NB, c_neg_one, dA(i,i+NB), ldda, dX(i,0), lddx, c_one, dB(i+NB,0), lddb, queue );
						cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( transA ), cublas_trans_const( MagmaNoTrans ),
							int(m-i-NB), int(n), int(NB),
							&c_neg_one, dA(i,i+NB), CUDA_R_16F, int(ldda),
							dX(i,0), CUDA_R_16F, int(lddx),
							&c_one,     dB(i+NB,0), CUDA_R_16F, int(lddb),
							CUDA_R_16F, ALGO);
					}
				}
			}
		}
	}
	else {  // side == MagmaRight
		// invert diagonal blocks
		if (flag)
			magmablas_htrtri_diag( uplo, diag, n, dA, ldda, d_dinvA, queue );

		if (transA == MagmaNoTrans) {
			if (uplo == MagmaLower) {
				// right, lower no-transpose
				// handle first block separately with alpha
				jb = (n % NB == 0) ? NB : (n % NB);
				i = n-jb;
			//	magma_sgemm( MagmaNoTrans, MagmaNoTrans, m, jb, jb, alpha, dB(0,i), lddb, d_dinvA(i), NB, c_zero, dX(0,i), lddx, queue );
				cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( MagmaNoTrans ), cublas_trans_const( MagmaNoTrans ),
							int(m), int(jb), int(jb),
							&h_alpha, dB(0,i), CUDA_R_16F, int(lddb),
							d_dinvA(i), CUDA_R_16F, int(NB),
							&c_zero,     dX(0,i), CUDA_R_16F, int(lddx),
							CUDA_R_16F, ALGO);
				if (i-NB >= 0) {
				//	magma_sgemm( MagmaNoTrans, MagmaNoTrans, m, i, jb, c_neg_one, dX(0,i), lddx, dA(i,0), ldda, alpha, dB, lddb, queue );
					cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( MagmaNoTrans ), cublas_trans_const( MagmaNoTrans ),
							int(m), int(i), int(jb),
							&c_neg_one, dX(0,i), CUDA_R_16F, int(lddx),
							dA(i,0), CUDA_R_16F, int(ldda),
							&h_alpha,     dB, CUDA_R_16F, int(lddb),
							CUDA_R_16F, ALGO);
					// remaining blocks
					for( i=n-jb-NB; i >= 0; i -= NB ) {
					//	magma_sgemm( MagmaNoTrans, MagmaNoTrans, m, NB, NB, c_one, dB(0,i), lddb, d_dinvA(i), NB, c_zero, dX(0,i), lddx, queue );
						cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( MagmaNoTrans ), cublas_trans_const( MagmaNoTrans ),
							int(m), int(NB), int(NB),
							&c_one, dB(0,i), CUDA_R_16F, int(lddb),
							d_dinvA(i), CUDA_R_16F, int(NB),
							&c_zero,     dX(0,i), CUDA_R_16F, int(lddx),
							CUDA_R_16F, ALGO);
						if (i-NB < 0)
							break;
					//	magma_sgemm( MagmaNoTrans, MagmaNoTrans, m, i, NB, c_neg_one, dX(0,i), lddx, dA(i,0), ldda, c_one, dB, lddb, queue );
						cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( MagmaNoTrans ), cublas_trans_const( MagmaNoTrans ),
							int(m), int(i), int(NB),
							&c_neg_one, dX(0,i), CUDA_R_16F, int(lddx),
							dA(i,0), CUDA_R_16F, int(ldda),
							&c_one,     dB, CUDA_R_16F, int(lddb),
							CUDA_R_16F, ALGO);
					}
				}
			}
			else {
				// right, upper no-transpose
				// handle first block separately with alpha
				jb = min(NB, n);
			//	magma_sgemm( MagmaNoTrans, MagmaNoTrans, m, jb, jb, alpha, dB, lddb, d_dinvA(0), NB, c_zero, dX, lddx, queue );
				cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( MagmaNoTrans ), cublas_trans_const( MagmaNoTrans ),
							int(m), int(jb), int(jb),
							&h_alpha, dB, CUDA_R_16F, int(lddb),
							d_dinvA(0), CUDA_R_16F, int(NB),
							&c_zero,     dX, CUDA_R_16F, int(lddx),
							CUDA_R_16F, ALGO);
				if (NB < n) {
				//	magma_sgemm( MagmaNoTrans, MagmaNoTrans, m, n-NB, NB, c_neg_one, dX, lddx, dA(0,NB), ldda, alpha, dB(0,NB), lddb, queue );
					cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( MagmaNoTrans ), cublas_trans_const( MagmaNoTrans ),
							int(m), int(n-NB), int(NB),
							&c_neg_one, dX, CUDA_R_16F, int(lddx),
							dA(0,NB), CUDA_R_16F, int(ldda),
							&h_alpha,     dB(0,NB), CUDA_R_16F, int(lddb),
							CUDA_R_16F, ALGO);
					// remaining blocks
					for( i=NB; i < n; i += NB ) {
						jb = min(NB, n-i);
					//	magma_sgemm( MagmaNoTrans, MagmaNoTrans, m, jb, jb, c_one, dB(0,i), lddb, d_dinvA(i), NB, c_zero, dX(0,i), lddx, queue );
						cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( MagmaNoTrans ), cublas_trans_const( MagmaNoTrans ),
							int(m), int(jb), int(jb),
							&c_one, dB(0,i), CUDA_R_16F, int(lddb),
							d_dinvA(i), CUDA_R_16F, int(NB),
							&c_zero,     dX(0,i), CUDA_R_16F, int(lddx),
							CUDA_R_16F, ALGO);
						if (i+NB >= n)
							break;
					//	magma_sgemm( MagmaNoTrans, MagmaNoTrans, m, n-i-NB, NB, c_neg_one, dX(0,i), lddx, dA(i,i+NB), ldda, c_one, dB(0,i+NB), lddb, queue );
						cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( MagmaNoTrans ), cublas_trans_const( MagmaNoTrans ),
							int(m), int(n-i-NB), int(NB),
							&c_neg_one, dX(0,i), CUDA_R_16F, int(lddx),
							dA(i,i+NB), CUDA_R_16F, int(ldda),
							&c_one,     dB(0,i+NB), CUDA_R_16F, int(lddb),
							CUDA_R_16F, ALGO);
					}
				}
			}
		}
		else { // transA == MagmaTrans || transA == MagmaConjTrans
			if (uplo == MagmaLower) {
				// right, lower transpose
				// handle first block separately with alpha
				jb = min(NB, n);
			//	magma_sgemm( MagmaNoTrans, transA, m, jb, jb, alpha, dB, lddb, d_dinvA(0), NB, c_zero, dX, lddx, queue );
				cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( MagmaNoTrans ), cublas_trans_const( transA ),
							int(m), int(jb), int(jb),
							&h_alpha, dB, CUDA_R_16F, int(lddb),
							d_dinvA(0), CUDA_R_16F, int(NB),
							&c_zero,     dX, CUDA_R_16F, int(lddx),
							CUDA_R_16F, ALGO);
				if (NB < n) {
				//	magma_sgemm( MagmaNoTrans, transA, m, n-NB, NB, c_neg_one, dX, lddx, dA(NB,0), ldda, alpha, dB(0,NB), lddb, queue );

					cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( MagmaNoTrans ), cublas_trans_const( transA ),
							int(m), int(n-NB), int(NB),
							&c_neg_one, dX, CUDA_R_16F, int(lddx),
							dA(NB,0), CUDA_R_16F, int(ldda),
							&h_alpha,     dB(0,NB), CUDA_R_16F, int(lddb),
							CUDA_R_16F, ALGO);
					// remaining blocks
					for( i=NB; i < n; i += NB ) {
						jb = min(NB, n-i);
					//	magma_sgemm( MagmaNoTrans, transA, m, jb, jb, c_one, dB(0,i), lddb, d_dinvA(i), NB, c_zero, dX(0,i), lddx, queue );
						cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( MagmaNoTrans ), cublas_trans_const( transA ),
							int(m), int(jb), int(jb),
							&c_one, dB(0,i), CUDA_R_16F, int(lddb),
							d_dinvA(i), CUDA_R_16F, int(NB),
							&c_zero,     dX(0,i), CUDA_R_16F, int(lddx),
							CUDA_R_16F, ALGO);
						if (i+NB >= n)
							break;
					//	magma_sgemm( MagmaNoTrans, transA, m, n-i-NB, NB, c_neg_one, dX(0,i), lddx, dA(NB+i,i), ldda, c_one, dB(0,i+NB), lddb, queue );
						cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( MagmaNoTrans ), cublas_trans_const(transA ),
							int(m), int(n-i-NB), int(NB),
							&c_neg_one, dX(0,i), CUDA_R_16F, int(lddx),
							dA(NB+i,i), CUDA_R_16F, int(ldda),
							&c_one,     dB(0,i+NB), CUDA_R_16F, int(lddb),
							CUDA_R_16F, ALGO);
					}
				}
			}
			else {
				// right, upper transpose
				// handle first block separately with alpha
				jb = (n % NB == 0) ? NB : (n % NB);
				i = n-jb;
			//	magma_sgemm( MagmaNoTrans, transA, m, jb, jb, alpha, dB(0,i), lddb, d_dinvA(i), NB, c_zero, dX(0,i), lddx, queue );
				cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( MagmaNoTrans ), cublas_trans_const( transA ),
							int(m), int(jb), int(jb),
							&h_alpha, dB(0,i), CUDA_R_16F, int(lddb),
							d_dinvA(i), CUDA_R_16F, int(NB),
							&c_zero,     dX(0,i), CUDA_R_16F, int(lddx),
							CUDA_R_16F, ALGO);
				if (i-NB >= 0) {
				//	magma_sgemm( MagmaNoTrans, transA, m, i, jb, c_neg_one, dX(0,i), lddx, dA(0,i), ldda, alpha, dB, lddb, queue );
					cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( MagmaNoTrans ), cublas_trans_const( transA ),
							int(m), int(i), int(jb),
							&c_neg_one, dX(0,i), CUDA_R_16F, int(lddx),
							dA(0,i), CUDA_R_16F, int(ldda),
							&h_alpha,     dB, CUDA_R_16F, int(lddb),
							CUDA_R_16F, ALGO);

					// remaining blocks
					for( i=n-jb-NB; i >= 0; i -= NB ) {
					//	magma_sgemm( MagmaNoTrans, transA, m, NB, NB, c_one, dB(0,i), lddb, d_dinvA(i), NB, c_zero, dX(0,i), lddx, queue );
						cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( MagmaNoTrans ), cublas_trans_const( transA ),
							int(m), int(NB), int(NB),
							&c_one, dB(0,i), CUDA_R_16F, int(lddb),
							d_dinvA(i), CUDA_R_16F, int(NB),
							&c_zero,     dX(0,i), CUDA_R_16F, int(lddx),
							CUDA_R_16F, ALGO);
						if (i-NB < 0)
							break;
					//	magma_sgemm( MagmaNoTrans, transA, m, i, NB, c_neg_one, dX(0,i), lddx, dA(0,i), ldda, c_one, dB, lddb, queue );
						cublasGemmEx( queue->cublas_handle(), 
							cublas_trans_const( MagmaNoTrans ), cublas_trans_const( transA ),
							int(m), int(i), int(NB),
							&c_neg_one, dX(0,i), CUDA_R_16F, int(lddx),
							dA(0,i), CUDA_R_16F, int(ldda),
							&c_one,     dB, CUDA_R_16F, int(lddb),
							CUDA_R_16F, ALGO);

					}
				}
			}
		}
	}
}


/***************************************************************************//**
									       Similar to magmablas_strsm_outofplace(), but copies result dX back to dB,
									       as in classical strsm interface.

									       @see magmablas_strsm_outofplace
									       @ingroup magma_trsm
									      *******************************************************************************/
	extern "C"
void magmablas_htrsm_work(
		magma_side_t side, magma_uplo_t uplo, magma_trans_t transA, magma_diag_t diag,
		magma_int_t m, magma_int_t n,
		float alpha,
		magmaHalf_const_ptr dA, magma_int_t ldda,
		magmaHalf_ptr       dB, magma_int_t lddb,
		magmaHalf_ptr       dX, magma_int_t lddx,
		magma_int_t flag,
		magmaHalf_ptr d_dinvA, magma_int_t dinvA_length,
		magma_queue_t queue )
{
	magmablas_htrsm_outofplace( side, uplo, transA, diag, m, n, alpha,
			dA, ldda, dB, lddb, dX, lddx, flag,
			d_dinvA, dinvA_length, queue );
	// copy X to B
	magmablas_hlacpy( MagmaFull, m, n, dX, lddx, dB, lddb, queue );
}


/***************************************************************************//**
									       Similar to magmablas_strsm_outofplace(), but allocates dX and d_dinvA
									       internally. This makes it a synchronous call, whereas
									       magmablas_strsm_outofplace() and magmablas_strsm_work() are asynchronous.

									       @see magmablas_strsm_work
									       @ingroup magma_trsm
									      *******************************************************************************/
	extern "C"
void magmablas_htrsm(
		magma_side_t side, magma_uplo_t uplo, magma_trans_t transA, magma_diag_t diag,
		magma_int_t m, magma_int_t n,
		float alpha,
		magmaHalf_const_ptr dA, magma_int_t ldda,
		magmaHalf_ptr       dB, magma_int_t lddb,
		magma_queue_t queue )
{
	magma_int_t nrowA = (side == MagmaLeft ? m : n);

	magma_int_t info = 0;
	if ( side != MagmaLeft && side != MagmaRight ) {
		info = -1;
	} else if ( uplo != MagmaUpper && uplo != MagmaLower ) {
		info = -2;
	} else if ( transA != MagmaNoTrans && transA != MagmaTrans && transA != MagmaConjTrans ) {
		info = -3;
	} else if ( diag != MagmaUnit && diag != MagmaNonUnit ) {
		info = -4;
	} else if (m < 0) {
		info = -5;
	} else if (n < 0) {
		info = -6;
	} else if (dA == NULL) {
		info = -8;
	} else if (ldda < max(1,nrowA)) {
		info = -9;
	} else if (dB == NULL) {
		info = -10;
	} else if (lddb < max(1,m)) {
		info = -11;
	}

	if (info != 0) {
		magma_xerbla( __func__, -(info) );
		return;
	}

	magmaHalf_ptr d_dinvA = NULL, dX = NULL;

	magma_int_t lddx = magma_roundup( m, 32 );
	magma_int_t size_x = lddx * n;
	magma_int_t dinvA_length;
	if ( side == MagmaLeft ) {
		dinvA_length = magma_roundup( m, NB ) * NB;
	}
	else {
		dinvA_length = magma_roundup( n, NB ) * NB;
	}

	magma_int_t rc1 = magma_malloc( (void**) &d_dinvA, dinvA_length * sizeof(magmaHalf) );
	magma_int_t rc2 = magma_malloc( (void**) &dX,      size_x       * sizeof(magmaHalf) );

	if ( rc1 != MAGMA_SUCCESS || rc2 != MAGMA_SUCCESS || d_dinvA == NULL || dX == NULL ) {
		info = MAGMA_ERR_DEVICE_ALLOC;
		magma_xerbla( __func__, -(info) );
	}
	else {
		magmablas_htrsm_work( side, uplo, transA, diag, m, n, alpha,
				dA, ldda, dB, lddb, dX, lddx, 1, d_dinvA, dinvA_length, queue );
	}

	magma_free( d_dinvA );
	magma_free( dX );
}

