/*
    -- MAGMA (version 2.0) --
       Univ. of Tennessee, Knoxville
       Univ. of California, Berkeley
       Univ. of Colorado, Denver
       @date

*/

#ifndef MAGMABLAS_H_H
#define MAGMABLAS_H_H

#include "magma_types.h"
#include "magma_copy.h"

// Half precision routines are available for C++ compilers only
#ifdef __cplusplus
extern "C" {

// =============================================================================
// conversion routines
void
magmablas_slag2h(
    magma_int_t m, magma_int_t n,
    float const * dA, magma_int_t lda,
    magmaHalf* dHA, magma_int_t ldha,
    magma_int_t *info, magma_queue_t queue);

void
magmablas_hlag2s(
    magma_int_t m, magma_int_t n,
    magmaHalf_const_ptr dA, magma_int_t lda,
    float             *dSA, magma_int_t ldsa,
    magma_queue_t queue );

void
magmablas_slag2h_batched(
    magma_int_t m, magma_int_t n,
    float const * const * dAarray, magma_int_t lda,
    magmaHalf** dHAarray, magma_int_t ldha,
    magma_int_t *info_array, magma_int_t batchCount, 
    magma_queue_t queue);

void
magmablas_hlag2s_batched(
    magma_int_t m, magma_int_t n,
    magmaHalf const * const * dAarray, magma_int_t lda,
    float               **dSAarray, magma_int_t ldsa,
    magma_int_t batchCount, magma_queue_t queue );

// =============================================================================
// Level 3 BLAS (alphabetical order)
void
magma_hgemm(
    magma_trans_t transA, magma_trans_t transB,
    magma_int_t m, magma_int_t n, magma_int_t k,
    magmaHalf alpha,
    magmaHalf_const_ptr dA, magma_int_t ldda,
    magmaHalf_const_ptr dB, magma_int_t lddb,
    magmaHalf beta,
    magmaHalf_ptr       dC, magma_int_t lddc,
    magma_queue_t queue );

void
magma_hgemmx(
    magma_trans_t transA, magma_trans_t transB,
    magma_int_t m, magma_int_t n, magma_int_t k,
    float alpha,
    magmaHalf_const_ptr dA, magma_int_t ldda,
    magmaHalf_const_ptr dB, magma_int_t lddb,
    float beta,
    float *dC, magma_int_t lddc,
    magma_queue_t queue );

// =============================================================================
// Auxiliary & Level 3 BLAS FP16 routines
void
magmablas_hlacpy(
    magma_uplo_t uplo,
    magma_int_t m, magma_int_t n,
    magmaHalf_const_ptr dA, magma_int_t ldda,
    magmaHalf_ptr       dB, magma_int_t lddb,
    magma_queue_t queue );

void
magmablas_hlascl(
    magma_type_t type, magma_int_t kl, magma_int_t ku,
    float cfrom, float cto,
    magma_int_t m, magma_int_t n,
    magmaHalf_ptr dA, magma_int_t ldda,
    magma_queue_t queue,
    magma_int_t *info );

void
magmablas_hmaxsc(
    magma_type_t type, magma_int_t kl, magma_int_t ku,
    float cfrom, float *max_diag,
    magma_int_t m, magma_int_t n,
    magmaHalf_ptr dA, magma_int_t ldda,
    magma_queue_t queue,
    magma_int_t *info );

void
magmablas_hlaset(
    magma_uplo_t uplo, magma_int_t m, magma_int_t n,
    float offdiag, float diag,
    magmaHalf_ptr dA, magma_int_t ldda,
    magma_queue_t queue );

void
magmablas_htranspose_inplace(
    magma_int_t n,
    magmaHalf_ptr dA, magma_int_t ldda,
    magma_queue_t queue );

void
magmablas_htranspose(
    magma_int_t m, magma_int_t n,
    magmaHalf_ptr dA,  magma_int_t ldda,
    magmaHalf_ptr dAT, magma_int_t lddat,
    magma_queue_t queue );

void
magmablas_htrtri_diag(
    magma_uplo_t uplo, magma_diag_t diag, magma_int_t n,
    magmaHalf_const_ptr dA, magma_int_t ldda,
    magmaHalf_ptr d_dinvA,
    magma_queue_t queue );

void
magmablas_htrsm(
    magma_side_t side, magma_uplo_t uplo, magma_trans_t transA, magma_diag_t diag,
    magma_int_t m, magma_int_t n,
    float alpha,
    magmaHalf_const_ptr dA, magma_int_t ldda,
    magmaHalf_ptr       dB, magma_int_t lddb,
    magma_queue_t queue );

void
magmablas_htrsm_outofplace(
    magma_side_t side, magma_uplo_t uplo, magma_trans_t transA, magma_diag_t diag,
    magma_int_t m, magma_int_t n,
    float alpha,
    magmaHalf_const_ptr dA, magma_int_t ldda,
    magmaHalf_ptr       dB, magma_int_t lddb,
    magmaHalf_ptr       dX, magma_int_t lddx,
    magma_int_t flag,
    magmaHalf_ptr d_dinvA, magma_int_t dinvA_length,
    magma_queue_t queue );

void
magmablas_htrsm_work(
    magma_side_t side, magma_uplo_t uplo, magma_trans_t transA, magma_diag_t diag,
    magma_int_t m, magma_int_t n,
    float alpha,
    magmaHalf_const_ptr dA, magma_int_t ldda,
    magmaHalf_ptr       dB, magma_int_t lddb,
    magmaHalf_ptr       dX, magma_int_t lddx,
    magma_int_t flag,
    magmaHalf_ptr d_dinvA, magma_int_t dinvA_length,
    magma_queue_t queue );

// =============================================================================
// FP16 LU / LASWP low-level CUDA kernels
void
magma_hgetf2trsm_2d_native(
    magma_int_t m, magma_int_t n,
    magmaHalf_ptr dA, magma_int_t ldda,
    magmaHalf_ptr dB, magma_int_t lddb,
    magma_queue_t queue );

magma_int_t
magma_hgetf2_native_fused(
    magma_int_t m, magma_int_t n,
    magmaHalf_ptr dA, magma_int_t ldda,
    magma_int_t *ipiv, magma_int_t gbstep,
    magma_int_t *flags,
    magma_int_t *info, magma_queue_t queue );

void
magma_hlaswp_rowparallel_native(
    magma_int_t n,
    magmaHalf_ptr dA, magma_int_t ldda,
    magmaHalf_ptr dB, magma_int_t lddb,
    magma_int_t k1, magma_int_t k2,
    magma_int_t *pivinfo, magma_queue_t queue );

void
magma_hlaswp_rowserial_native(
    magma_int_t n,
    magmaHalf_ptr dA, magma_int_t ldda,
    magma_int_t k1, magma_int_t k2,
    magma_int_t *dipiv, magma_queue_t queue );

void
magma_hlaswp_columnserial(
    magma_int_t n,
    magmaHalf_ptr dA, magma_int_t lda,
    magma_int_t k1, magma_int_t k2,
    magma_int_t *dipiv, magma_queue_t queue );
}

#endif
#endif // MAGMABLAS_H_H
