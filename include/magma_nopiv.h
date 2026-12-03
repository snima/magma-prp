/*
    -- MAGMA (version 2.10.0) --
       Univ. of Tennessee, Knoxville
       Univ. of California, Berkeley
       Univ. of Colorado, Denver
       @date 2024
*/

#ifndef MAGMA_NOPIV_H
#define MAGMA_NOPIV_H

#include "magma_types.h"

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// MAGMA BLAS No-Pivoting Kernels

magma_int_t
magma_dscal_dger_nopiv_native(
    magma_int_t m, magma_int_t n, magma_int_t step,
    magmaDouble_ptr dA, magma_int_t lda,
    magma_int_t *info, magma_int_t gbstep,
    magma_queue_t queue );

// =============================================================================
// MAGMA Native GPU No-Pivoting LU (double & single precision)

magma_int_t
magma_dgetf2_nopiv_native(
    magma_int_t m, magma_int_t n,
    magmaDouble_ptr dA, magma_int_t ldda,
    magma_int_t *dinfo, magma_int_t gbstep,
    magma_queue_t queue );

magma_int_t
magma_dgetrf_recpanel_nopiv_native(
    magma_int_t m, magma_int_t n,
    magmaDouble_ptr dA, magma_int_t ldda,
    magma_int_t *dinfo, magma_int_t gbstep,
    magma_queue_t queue );

magma_int_t
magma_dgetrf_nopiv_native_expert(
    magma_int_t m, magma_int_t n,
    magmaDouble_ptr dA, magma_int_t ldda,
    magma_int_t *info, magma_mode_t mode );

magma_int_t
magma_dgetrf_nopiv_native(
    magma_int_t m, magma_int_t n,
    magmaDouble_ptr dA, magma_int_t ldda,
    magma_int_t *info );

magma_int_t
magma_sgetf2_nopiv_native(
    magma_int_t m, magma_int_t n,
    magmaFloat_ptr sA, magma_int_t ldda,
    magma_int_t *sipiv, magma_int_t *sipivinfo,
    magma_int_t *sinfo, magma_int_t gbstep,
    magma_queue_t queue, magma_queue_t update_queue );

magma_int_t
magma_sgetrf_recpanel_nopiv_native(
    magma_int_t m, magma_int_t n,
    magmaFloat_ptr sA, magma_int_t ldda,
    magma_int_t *sipiv, magma_int_t *sipivinfo,
    magma_int_t *sinfo, magma_int_t gbstep,
    magma_queue_t queue, magma_queue_t update_queue );

magma_int_t
magma_sgetrf_nopiv_native_expert(
    magma_int_t m, magma_int_t n,
    magmaFloat_ptr sA, magma_int_t ldda,
    magma_int_t *info, magma_mode_t mode );

magma_int_t
magma_sgetrf_nopiv_native(
    magma_int_t m, magma_int_t n,
    magmaFloat_ptr sA, magma_int_t ldda,
    magma_int_t *info );

#ifdef __cplusplus
}
#endif

#endif // MAGMA_NOPIV_H
