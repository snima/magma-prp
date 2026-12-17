/*
    -- MAGMA (version 2.0) --
       Univ. of Tennessee, Knoxville
       Univ. of California, Berkeley
       Univ. of Colorado, Denver
       @date

       @author Peng Du
       @author Tingxing Dong
       @author Mark Gates
       @author Nima Sahraneshinsamani (Universitat Jaume I)
       @author Sandra Catalan (Universitat Jaume I)
       @author Jose R. Herrero (Universitat Politecnica de Catalunya)

       FP16 version of ztrsm.cu: the gemm calls use magma_hgemm, and the
       diagonal blocks are inverted by magmablas_htrtri_diag.
*/
#include <cuda.h>    // for CUDA_VERSION
#include "magma_internal.h"

#define TRTRI_NONBATCHED
#include "htrtri.cuh"  // get NB from htrtri

#if CUDA_VERSION >= 7500 || defined(MAGMA_HAVE_HIP)

/******************************************************************************/
// Data path, all in FP16 in GPU memory:
//   1. the NB-by-NB diagonal blocks of A are inverted into d_dinvA
//      (magmablas_htrtri_diag, if flag is nonzero);
//   2. block by block, X_i = inv(A_ii) * B_i, and the blocks of B not yet
//      solved are updated, B = B - A_ki * X_i; both are magma_hgemm calls;
//   3. magmablas_htrsm_work copies X from dX to dB.
static bool htrsm_outofplace(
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

    const magmaHalf c_neg_one = __float2half_rn( MAGMA_S_NEG_ONE );
    const magmaHalf c_one     = __float2half_rn( MAGMA_S_ONE );
    const magmaHalf c_zero    = __float2half_rn( MAGMA_S_ZERO );
    const magmaHalf h_alpha   = __float2half_rn( alpha );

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
        magma_xerbla( "magmablas_htrsm_work", -(info) );
        return false;
    }

    // quick return if possible.
    if (m == 0 || n == 0) return true;
    if (alpha == 0) {
        // X = 0; the bit pattern of FP16 zero is all zeros
        cudaMemset2DAsync( dX, lddx*sizeof(magmaHalf), 0, m*sizeof(magmaHalf), n,
                           queue->cuda_stream() );
        return true;
    }

    if (side == MagmaLeft) {
        // invert diagonal blocks
        if (flag)
            magmablas_htrtri_diag( uplo, diag, m, dA, ldda, d_dinvA, queue );

        if (transA == MagmaNoTrans) {
            if (uplo == MagmaLower) {
                // left, lower no-transpose
                // handle first block separately with alpha
                jb = min(NB, m);

                magma_hgemm( MagmaNoTrans, MagmaNoTrans, jb, n, jb, h_alpha, d_dinvA(0), NB, dB, lddb, c_zero, dX, lddx, queue );
                if (NB < m) {
                    magma_hgemm( MagmaNoTrans, MagmaNoTrans, m-NB, n, NB, c_neg_one, dA(NB,0), ldda, dX, lddx, h_alpha, dB(NB,0), lddb, queue );

                    // remaining blocks
                    for( i=NB; i < m; i += NB ) {
                        jb = min(m-i, NB);
                        magma_hgemm( MagmaNoTrans, MagmaNoTrans, jb, n, jb, c_one, d_dinvA(i), NB, dB(i,0), lddb, c_zero, dX(i,0), lddx, queue );

                        if (i+NB >= m)
                            break;
                        magma_hgemm( MagmaNoTrans, MagmaNoTrans, m-i-NB, n, NB, c_neg_one, dA(i+NB,i), ldda, dX(i,0), lddx, c_one, dB(i+NB,0), lddb, queue );
                    }
                }
            }
            else {
                // left, upper no-transpose
                // handle first block separately with alpha
                jb = (m % NB == 0) ? NB : (m % NB);
                i = m-jb;
                magma_hgemm( MagmaNoTrans, MagmaNoTrans, jb, n, jb, h_alpha, d_dinvA(i), NB, dB(i,0), lddb, c_zero, dX(i,0), lddx, queue );
                if (i-NB >= 0) {
                    magma_hgemm( MagmaNoTrans, MagmaNoTrans, i, n, jb, c_neg_one, dA(0,i), ldda, dX(i,0), lddx, h_alpha, dB, lddb, queue );
                    // remaining blocks
                    for( i=m-jb-NB; i >= 0; i -= NB ) {
                        magma_hgemm( MagmaNoTrans, MagmaNoTrans, NB, n, NB, c_one, d_dinvA(i), NB, dB(i,0), lddb, c_zero, dX(i,0), lddx, queue );
                        if (i-NB < 0)
                            break;
                        magma_hgemm( MagmaNoTrans, MagmaNoTrans, i, n, NB, c_neg_one, dA(0,i), ldda, dX(i,0), lddx, c_one, dB, lddb, queue );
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
                magma_hgemm( transA, MagmaNoTrans, jb, n, jb, h_alpha, d_dinvA(i), NB, dB(i,0), lddb, c_zero, dX(i,0), lddx, queue );
                if (i-NB >= 0) {
                    magma_hgemm( transA, MagmaNoTrans, i, n, jb, c_neg_one, dA(i,0), ldda, dX(i,0), lddx, h_alpha, dB, lddb, queue );
                    // remaining blocks
                    for( i=m-jb-NB; i >= 0; i -= NB ) {
                        magma_hgemm( transA, MagmaNoTrans, NB, n, NB, c_one, d_dinvA(i), NB, dB(i,0), lddb, c_zero, dX(i,0), lddx, queue );
                        if (i-NB < 0)
                            break;
                        magma_hgemm( transA, MagmaNoTrans, i, n, NB, c_neg_one, dA(i,0), ldda, dX(i,0), lddx, c_one, dB, lddb, queue );
                    }
                }
            }
            else {
                // left, upper transpose
                // handle first block separately with alpha
                jb = min(NB, m);
                magma_hgemm( transA, MagmaNoTrans, jb, n, jb, h_alpha, d_dinvA(0), NB, dB, lddb, c_zero, dX, lddx, queue );
                if (NB < m) {
                    magma_hgemm( transA, MagmaNoTrans, m-NB, n, NB, c_neg_one, dA(0, NB), ldda, dX, lddx, h_alpha, dB(NB,0), lddb, queue );
                    // remaining blocks
                    for( i=NB; i < m; i += NB ) {
                        jb = min(m-i, NB);
                        magma_hgemm( transA, MagmaNoTrans, jb, n, jb, c_one, d_dinvA(i), NB, dB(i,0), lddb, c_zero, dX(i,0), lddx, queue );
                        if (i+NB >= m)
                            break;
                        magma_hgemm( transA, MagmaNoTrans, m-i-NB, n, NB, c_neg_one, dA(i,i+NB), ldda, dX(i,0), lddx, c_one, dB(i+NB,0), lddb, queue );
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
                magma_hgemm( MagmaNoTrans, MagmaNoTrans, m, jb, jb, h_alpha, dB(0,i), lddb, d_dinvA(i), NB, c_zero, dX(0,i), lddx, queue );
                if (i-NB >= 0) {
                    magma_hgemm( MagmaNoTrans, MagmaNoTrans, m, i, jb, c_neg_one, dX(0,i), lddx, dA(i,0), ldda, h_alpha, dB, lddb, queue );
                    // remaining blocks
                    for( i=n-jb-NB; i >= 0; i -= NB ) {
                        magma_hgemm( MagmaNoTrans, MagmaNoTrans, m, NB, NB, c_one, dB(0,i), lddb, d_dinvA(i), NB, c_zero, dX(0,i), lddx, queue );
                        if (i-NB < 0)
                            break;
                        magma_hgemm( MagmaNoTrans, MagmaNoTrans, m, i, NB, c_neg_one, dX(0,i), lddx, dA(i,0), ldda, c_one, dB, lddb, queue );
                    }
                }
            }
            else {
                // right, upper no-transpose
                // handle first block separately with alpha
                jb = min(NB, n);
                magma_hgemm( MagmaNoTrans, MagmaNoTrans, m, jb, jb, h_alpha, dB, lddb, d_dinvA(0), NB, c_zero, dX, lddx, queue );
                if (NB < n) {
                    magma_hgemm( MagmaNoTrans, MagmaNoTrans, m, n-NB, NB, c_neg_one, dX, lddx, dA(0,NB), ldda, h_alpha, dB(0,NB), lddb, queue );
                    // remaining blocks
                    for( i=NB; i < n; i += NB ) {
                        jb = min(NB, n-i);
                        magma_hgemm( MagmaNoTrans, MagmaNoTrans, m, jb, jb, c_one, dB(0,i), lddb, d_dinvA(i), NB, c_zero, dX(0,i), lddx, queue );
                        if (i+NB >= n)
                            break;
                        magma_hgemm( MagmaNoTrans, MagmaNoTrans, m, n-i-NB, NB, c_neg_one, dX(0,i), lddx, dA(i,i+NB), ldda, c_one, dB(0,i+NB), lddb, queue );
                    }
                }
            }
        }
        else { // transA == MagmaTrans || transA == MagmaConjTrans
            if (uplo == MagmaLower) {
                // right, lower transpose
                // handle first block separately with alpha
                jb = min(NB, n);
                magma_hgemm( MagmaNoTrans, transA, m, jb, jb, h_alpha, dB, lddb, d_dinvA(0), NB, c_zero, dX, lddx, queue );
                if (NB < n) {

                    magma_hgemm( MagmaNoTrans, transA, m, n-NB, NB, c_neg_one, dX, lddx, dA(NB,0), ldda, h_alpha, dB(0,NB), lddb, queue );
                    // remaining blocks
                    for( i=NB; i < n; i += NB ) {
                        jb = min(NB, n-i);
                        magma_hgemm( MagmaNoTrans, transA, m, jb, jb, c_one, dB(0,i), lddb, d_dinvA(i), NB, c_zero, dX(0,i), lddx, queue );
                        if (i+NB >= n)
                            break;
                        magma_hgemm( MagmaNoTrans, transA, m, n-i-NB, NB, c_neg_one, dX(0,i), lddx, dA(NB+i,i), ldda, c_one, dB(0,i+NB), lddb, queue );
                    }
                }
            }
            else {
                // right, upper transpose
                // handle first block separately with alpha
                jb = (n % NB == 0) ? NB : (n % NB);
                i = n-jb;
                magma_hgemm( MagmaNoTrans, transA, m, jb, jb, h_alpha, dB(0,i), lddb, d_dinvA(i), NB, c_zero, dX(0,i), lddx, queue );
                if (i-NB >= 0) {
                    magma_hgemm( MagmaNoTrans, transA, m, i, jb, c_neg_one, dX(0,i), lddx, dA(0,i), ldda, h_alpha, dB, lddb, queue );

                    // remaining blocks
                    for( i=n-jb-NB; i >= 0; i -= NB ) {
                        magma_hgemm( MagmaNoTrans, transA, m, NB, NB, c_one, dB(0,i), lddb, d_dinvA(i), NB, c_zero, dX(0,i), lddx, queue );
                        if (i-NB < 0)
                            break;
                        magma_hgemm( MagmaNoTrans, transA, m, i, NB, c_neg_one, dX(0,i), lddx, dA(0,i), ldda, c_one, dB, lddb, queue );

                    }
                }
            }
        }
    }
    return true;
}

/***************************************************************************//**
    Solves a triangular system in FP16, like magmablas_strsm_work:
        op(A)*X = alpha*B  or  X*op(A) = alpha*B,
    where alpha is given in float and converted to FP16.
    The diagonal blocks of A are inverted into d_dinvA if flag is nonzero,
    the solution is computed in the workspace dX, and copied back to dB.
    The arguments are the same as in magmablas_strsm_work.

    @see magmablas_strsm_work
    @ingroup magma_trsm
*******************************************************************************/
extern "C" void magmablas_htrsm_work(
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
    if (!htrsm_outofplace( side, uplo, transA, diag, m, n, alpha,
            dA, ldda, dB, lddb, dX, lddx, flag,
            d_dinvA, dinvA_length, queue )) return;
    // copy X to B
    magma_copymatrix_async( m, n, sizeof(magmaHalf), dX, lddx, dB, lddb, queue );
}

/***************************************************************************//**
    Similar to magmablas_htrsm_work, but allocates dX and d_dinvA
    internally. This makes it a synchronous call, whereas
    magmablas_htrsm_work is asynchronous.

    @see magmablas_htrsm_work
    @ingroup magma_trsm
*******************************************************************************/
extern "C" void magmablas_htrsm(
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

    if (m == 0 || n == 0) return;

    magmaHalf_ptr d_dinvA = NULL, dX = NULL;

    magma_int_t lddx = magma_roundup( m, 32 );
    size_t size_x = size_t(lddx) * n;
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

#endif // CUDA_VERSION >= 7500 || defined(MAGMA_HAVE_HIP)
