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

       FP16 version of ztrsm.cu: the gemm calls use magma_hgemm. Unlike
       ztrsm.cu, only IB-by-IB (16-by-16) diagonal blocks are inverted, and
       the solve is recursive; see the comment above htrsm_recursive.
*/
#include <cuda.h>    // for CUDA_VERSION
#include "magma_internal.h"

#define TRTRI_NONBATCHED
#include "htrtri.cuh"  // get NB from htrtri

#if CUDA_VERSION >= 7500 || defined(MAGMA_HAVE_HIP)

/******************************************************************************/
// Why only 16-by-16 diagonal blocks are inverted in FP16.
// ztrsm.cu inverts NB-by-NB (128-by-128) diagonal blocks. For a unit lower
// triangular matrix with |l_ij| <= 1, as in LU with partial pivoting, the
// entries of the inverse of a k-by-k block can be as large as 2^(k-2). In FP16
// (largest value 65504) the inverse can then overflow for k >= 18, and the
// solution becomes NaN although it is representable; well before overflow,
// the large entries also cancel and lose accuracy. For k = 16 the entries are
// at most 2^14, so this code inverts only IB-by-IB (16-by-16) blocks, and
// solves recursively: the triangular matrix is split in two halves, one half
// is solved, the other right-hand side is updated with one magma_hgemm, and
// the other half is solved. Most of the work is in the large magma_hgemm
// calls of the first levels, as with the NB-by-NB blocks.
//
// The inverse of the IB-by-IB diagonal block starting at row k is stored in
// d_dinvA at the same place as in magmablas_htrtri_diag, i.e., inside the
// NB-by-NB block that contains it. The diagonal IB-by-IB blocks of an
// NB-by-NB inverse are the inverses of the IB-by-IB blocks, so d_dinvA
// computed by magmablas_htrtri_diag (flag = 0) can also be used.
#define d_dinvA(k_) (d_dinvA + ((k_)/NB)*NB*NB + ((k_)%NB)*(NB+1))

// Inverts the IB-by-IB diagonal blocks of the n-by-n triangular matrix A.
static void htrsm_invert_diag_blocks(
        magma_uplo_t uplo, magma_diag_t diag, magma_int_t n,
        magmaHalf_const_ptr dA, magma_int_t ldda,
        magmaHalf_ptr d_dinvA, magma_queue_t queue )
{
    int nblocks = magma_ceildiv( n, IB );
    if (uplo == MagmaLower) {
        htrtri_diag_lower_kernel
            <<< nblocks, IB, 0, queue->cuda_stream() >>>
            ( diag, n, dA, ldda, d_dinvA );
    }
    else {
        htrtri_diag_upper_kernel
            <<< nblocks, IB, 0, queue->cuda_stream() >>>
            ( diag, n, dA, ldda, d_dinvA );
    }
}

// Solves op(A)*X = alpha*B (side = MagmaLeft) or X*op(A) = alpha*B
// (side = MagmaRight) into dX, where dA points to the diagonal element k0 of
// the full triangular matrix, whose IB-by-IB diagonal blocks are inverted in
// d_dinvA. Blocks of B not yet solved are overwritten by the updates.
static void htrsm_recursive(
        magma_side_t side, magma_uplo_t uplo, magma_trans_t transA,
        magma_int_t m, magma_int_t n,
        magmaHalf alpha,
        magmaHalf_const_ptr dA, magma_int_t ldda,
        magmaHalf_ptr       dB, magma_int_t lddb,
        magmaHalf_ptr       dX, magma_int_t lddx,
        magmaHalf_const_ptr d_dinvA, magma_int_t k0,
        magma_queue_t queue )
{
    #define dA(i_, j_) (dA + (i_) + (j_)*ldda)
    #define dB(i_, j_) (dB + (i_) + (j_)*lddb)
    #define dX(i_, j_) (dX + (i_) + (j_)*lddx)

    const magmaHalf c_neg_one = __float2half_rn( MAGMA_S_NEG_ONE );
    const magmaHalf c_one     = __float2half_rn( MAGMA_S_ONE );
    const magmaHalf c_zero    = __float2half_rn( MAGMA_S_ZERO );

    // order of A
    const magma_int_t k = (side == MagmaLeft ? m : n);
    if (k <= IB) {
        // X = alpha * op(inv(A)) * B  or  X = alpha * B * op(inv(A))
        if (side == MagmaLeft) {
            magma_hgemm( transA, MagmaNoTrans, m, n, m, alpha, d_dinvA(k0), NB, dB, lddb, c_zero, dX, lddx, queue );
        }
        else {
            magma_hgemm( MagmaNoTrans, transA, m, n, n, alpha, dB, lddb, d_dinvA(k0), NB, c_zero, dX, lddx, queue );
        }
        return;
    }

    // split op(A) into 2-by-2 blocks; k1 is a multiple of IB, so that the
    // diagonal blocks of both halves start at the inverted IB-by-IB blocks
    const magma_int_t k1 = magma_roundup( k/2, IB );
    const magma_int_t k2 = k - k1;
    const bool notrans = (transA == MagmaNoTrans);
    const bool op_lower = ((uplo == MagmaLower) == notrans);  // op(A) is lower triangular
    magmaHalf_const_ptr opA12 = (notrans ? dA(0, k1) : dA(k1, 0));  // op(A)(0:k1-1, k1:k-1)
    magmaHalf_const_ptr opA21 = (notrans ? dA(k1, 0) : dA(0, k1));  // op(A)(k1:k-1, 0:k1-1)

    if (side == MagmaLeft) {
        if (op_lower) {
            // X1 = op(A11) \ (alpha*B1);  B2 = alpha*B2 - op(A)21*X1;  X2 = op(A22) \ B2
            htrsm_recursive( side, uplo, transA, k1, n, alpha, dA, ldda, dB, lddb, dX, lddx, d_dinvA, k0, queue );
            magma_hgemm( transA, MagmaNoTrans, k2, n, k1, c_neg_one, opA21, ldda, dX, lddx, alpha, dB(k1,0), lddb, queue );
            htrsm_recursive( side, uplo, transA, k2, n, c_one, dA(k1,k1), ldda, dB(k1,0), lddb, dX(k1,0), lddx, d_dinvA, k0+k1, queue );
        }
        else {
            // X2 first, then X1
            htrsm_recursive( side, uplo, transA, k2, n, alpha, dA(k1,k1), ldda, dB(k1,0), lddb, dX(k1,0), lddx, d_dinvA, k0+k1, queue );
            magma_hgemm( transA, MagmaNoTrans, k1, n, k2, c_neg_one, opA12, ldda, dX(k1,0), lddx, alpha, dB, lddb, queue );
            htrsm_recursive( side, uplo, transA, k1, n, c_one, dA, ldda, dB, lddb, dX, lddx, d_dinvA, k0, queue );
        }
    }
    else {
        if (! op_lower) {
            // X1 = (alpha*B1) / op(A11);  B2 = alpha*B2 - X1*op(A)12;  X2 = B2 / op(A22)
            htrsm_recursive( side, uplo, transA, m, k1, alpha, dA, ldda, dB, lddb, dX, lddx, d_dinvA, k0, queue );
            magma_hgemm( MagmaNoTrans, transA, m, k2, k1, c_neg_one, dX, lddx, opA12, ldda, alpha, dB(0,k1), lddb, queue );
            htrsm_recursive( side, uplo, transA, m, k2, c_one, dA(k1,k1), ldda, dB(0,k1), lddb, dX(0,k1), lddx, d_dinvA, k0+k1, queue );
        }
        else {
            // X2 first, then X1
            htrsm_recursive( side, uplo, transA, m, k2, alpha, dA(k1,k1), ldda, dB(0,k1), lddb, dX(0,k1), lddx, d_dinvA, k0+k1, queue );
            magma_hgemm( MagmaNoTrans, transA, m, k1, k2, c_neg_one, dX(0,k1), lddx, opA21, ldda, alpha, dB, lddb, queue );
            htrsm_recursive( side, uplo, transA, m, k1, c_one, dA, ldda, dB, lddb, dX, lddx, d_dinvA, k0, queue );
        }
    }

    #undef dA
    #undef dB
    #undef dX
}


/******************************************************************************/
// Data path, all in FP16 in GPU memory:
//   1. the IB-by-IB diagonal blocks of A are inverted into d_dinvA
//      (if flag is nonzero);
//   2. htrsm_recursive computes X in dX (magma_hgemm calls);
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
    const magmaHalf h_alpha = __float2half_rn( alpha );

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

    // invert the IB-by-IB diagonal blocks, then solve
    if (flag) {
        htrsm_invert_diag_blocks( uplo, diag, nrowA, dA, ldda, d_dinvA, queue );
    }
    htrsm_recursive( side, uplo, transA, m, n, h_alpha, dA, ldda, dB, lddb, dX, lddx,
                     d_dinvA, 0, queue );

    return true;
}

#undef d_dinvA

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
