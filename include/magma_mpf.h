/*
    -- MAGMA (version 2.10.0) --
       Univ. of Tennessee, Knoxville
       Univ. of California, Berkeley
       Univ. of Colorado, Denver
       @date 2024

       @author Nima Sahraneshinsamani
       @note   Mixed-Precision Panel Factorization (MPF) developed under the supervision and with
               conceptual contributions from Prof. José R. Herrero.
*/

#ifndef MAGMA_MPF_H
#define MAGMA_MPF_H

#include "magma_types.h"

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// Mixed-Precision Panel Factorization (MPF): FP16 panel pivoting + FP64 no-pivoting factorization

magma_int_t
magma_dgetrf_mpf_gpu_expert(
    magma_int_t m, magma_int_t n,
    magmaDouble_ptr dA, magma_int_t ldda,
    magma_int_t *ipiv,
    magma_int_t *info, magma_mode_t mode );

magma_int_t
magma_dgetrf_mpf_gpu(
    magma_int_t m, magma_int_t n,
    magmaDouble_ptr dA, magma_int_t ldda,
    magma_int_t *ipiv,
    magma_int_t *info );

magma_int_t
magma_dgetrf_mpf_native(
    magma_int_t m, magma_int_t n,
    magmaDouble_ptr dA, magma_int_t ldda,
    magma_int_t *ipiv,
    magma_int_t *info );

#ifdef __cplusplus
}
#endif

#endif // MAGMA_MPF_H
