/*
    -- MAGMA (version 2.10.0) --
       Univ. of Tennessee, Knoxville
       Univ. of California, Berkeley
       Univ. of Colorado, Denver
       @date 2024
*/

#ifndef MAGMA_H_H
#define MAGMA_H_H

#include "magma_types.h"

#if defined(MAGMA_HAVE_CUDA) || defined(MAGMA_HAVE_HIP)

#ifdef __cplusplus
extern "C" {
#endif

magma_int_t
magma_hgetf2_native(
    magma_int_t m, magma_int_t n,
    magmaHalf_ptr dA, magma_int_t ldda,
    magma_int_t *dipiv, magma_int_t *dipivinfo,
    magma_int_t *dinfo, magma_int_t gbstep,
    magma_queue_t queue, magma_queue_t update_queue );

magma_int_t
magma_hgetrf_recpanel_native(
    magma_int_t m, magma_int_t n,
    magmaHalf_ptr dA, magma_int_t ldda,
    magma_int_t *dipiv, magma_int_t *dipivinfo,
    magma_int_t *dinfo, magma_int_t gbstep,
    magma_queue_t queue, magma_queue_t update_queue );

magma_int_t
magma_hgetrf_recpanel_work_native(
    magma_int_t m, magma_int_t n,
    magmaHalf_ptr dA, magma_int_t ldda,
    magma_int_t *dipiv, magma_int_t *dipivinfo,
    magma_int_t *dinfo, magma_int_t gbstep,
    magmaHalf_ptr d_dinvA, magmaHalf_ptr dX,
    magma_queue_t queue, magma_queue_t update_queue );

magma_int_t
magma_dhgetrf_gpu_expert(
    magma_int_t m, magma_int_t n,
    magmaDouble_ptr dA, magma_int_t ldda,
    magma_int_t *ipiv,
    magma_int_t *info, magma_mode_t mode );

magma_int_t
magma_dhgetrf_native(
    magma_int_t m, magma_int_t n,
    magmaDouble_ptr dA, magma_int_t ldda,
    magma_int_t *ipiv,
    magma_int_t *info );

#ifdef __cplusplus
}
#endif

#endif // MAGMA_HAVE_CUDA || MAGMA_HAVE_HIP

#endif // MAGMA_H_H
