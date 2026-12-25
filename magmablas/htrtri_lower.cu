/*
    -- MAGMA (version 2.0) --
       Univ. of Tennessee, Knoxville
       Univ. of California, Berkeley
       Univ. of Colorado, Denver
       @date

       @author Peng Du
       @author Tingxing Dong
       @author Mark Gates
       @author Azzam Haidar
       @author Nima Sahraneshinsamani (Universitat Jaume I)
       @author Sandra Catalan (Universitat Jaume I)
       @author Jose R. Herrero (Universitat Politecnica de Catalunya)

       FP16 version of ztrtri_lower.cu.

       This file implements lower case, and is called by htrtri_diag.cu.
       It's convenient to have separate files for lower & upper, to diff the sources.
*/
#include <cuda.h>    // for CUDA_VERSION
#include "magma_internal.h"

#define TRTRI_NONBATCHED
#include "htrtri.cuh"
#include "htrtri_lower_device.cuh"

#if CUDA_VERSION >= 7500 || defined(MAGMA_HAVE_HIP)

/******************************************************************************/
__global__ void
htrtri_diag_lower_kernel(
    magma_diag_t diag, int n, const __half *A, int lda, __half *d_dinvA)
{
    htrtri_diag_lower_device(diag, n, A, lda, d_dinvA);
}

/******************************************************************************/
__global__ void
triple_hgemm16_part1_lower_kernel(
    int n, const __half *Ain, int lda, __half *d_dinvA, int jb, int npages)
{
    triple_hgemm16_part1_lower_device( n, Ain, lda, d_dinvA, jb, npages);
}

/******************************************************************************/
__global__ void
triple_hgemm16_part2_lower_kernel(
    int n, const __half *Ain, int lda, __half *d_dinvA, int jb, int npages)
{
    triple_hgemm16_part2_lower_device( n,  Ain, lda, d_dinvA, jb, npages);
}

/******************************************************************************/
__global__ void
triple_hgemm32_part1_lower_kernel(
    int n, const __half *Ain, int lda, __half *d_dinvA, int jb, int npages)
{
    triple_hgemm32_part1_lower_device( n, Ain, lda, d_dinvA, jb, npages);
}

/******************************************************************************/
__global__ void
triple_hgemm32_part2_lower_kernel(
    int n, const __half *Ain, int lda, __half *d_dinvA, int jb, int npages)
{
    triple_hgemm32_part2_lower_device( n, Ain, lda, d_dinvA, jb, npages);
}

/******************************************************************************/
__global__ void
triple_hgemm64_part1_lower_kernel(
    int n, const __half *Ain, int lda, __half *d_dinvA, int jb, int npages)
{
    triple_hgemm64_part1_lower_device( n, Ain, lda, d_dinvA, jb, npages);
}

/******************************************************************************/
__global__ void
triple_hgemm64_part2_lower_kernel(
    int n, const __half *Ain, int lda, __half *d_dinvA, int jb, int npages)
{
    triple_hgemm64_part2_lower_device( n, Ain, lda, d_dinvA, jb, npages);
}

/******************************************************************************/
__global__ void
triple_hgemm_above64_part1_lower_kernel(
    int n, const __half *Ain, int lda, __half *d_dinvA, int jb, int npages)
{
    triple_hgemm_above64_part1_lower_device( n, Ain, lda, d_dinvA, jb, npages);
}

/******************************************************************************/
__global__ void
triple_hgemm_above64_part2_lower_kernel(
    int n, const __half *Ain, int lda, __half *d_dinvA, int jb, int npages)
{
    triple_hgemm_above64_part2_lower_device( n, Ain, lda, d_dinvA, jb, npages);
}

/******************************************************************************/
__global__ void
triple_hgemm_above64_part3_lower_kernel(
    int n, const __half *Ain, int lda, __half *d_dinvA, int jb, int npages)
{
    triple_hgemm_above64_part3_lower_device( n, Ain, lda, d_dinvA, jb, npages);
}

#endif // CUDA_VERSION >= 7500 || defined(MAGMA_HAVE_HIP)
