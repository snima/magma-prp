/*
    -- MAGMA (version 2.5.4) --
       Univ. of Tennessee, Knoxville
       Univ. of California, Berkeley
       Univ. of Colorado, Denver
       @date October 2020


       @author Peng Du
       @author Tingxing Dong
       @author Mark Gates
       @author Azzam Haidar
       @author Ahmad Abdelfattah
       
       This file implements upper case, and is called by strtri_kernel.cu.
       It's convenient to have separate files for lower & upper, to diff the sources.
*/

#include "magma_internal.h"

#define TRTRI_NONBATCHED
#include "htrtri.cuh"
#include "htrtri_upper_device.cuh"


/******************************************************************************/
__global__ void
htrtri_diag_upper_kernel(
    magma_diag_t diag, int n, const __half *A, int lda, __half *d_dinvA)
{
    htrtri_diag_upper_device(diag, n, A, lda, d_dinvA);
}


/******************************************************************************/
__global__ void
triple_hgemm16_part1_upper_kernel(
    int n, const __half *Ain, int lda, __half *d_dinvA, int jb, int npages)
{
    triple_hgemm16_part1_upper_device( n, Ain, lda, d_dinvA, jb, npages);
}


/******************************************************************************/
__global__ void
triple_hgemm16_part2_upper_kernel(
    int n, const __half *Ain, int lda, __half *d_dinvA, int jb, int npages)
{
    triple_hgemm16_part2_upper_device( n,  Ain, lda, d_dinvA, jb, npages);
}


/******************************************************************************/
__global__ void
triple_hgemm32_part1_upper_kernel(
    int n, const __half *Ain, int lda, __half *d_dinvA, int jb, int npages)
{
    triple_hgemm32_part1_upper_device( n, Ain, lda, d_dinvA, jb, npages);
}


/******************************************************************************/
__global__ void
triple_hgemm32_part2_upper_kernel(
    int n, const __half *Ain, int lda, __half *d_dinvA, int jb, int npages)
{
    triple_hgemm32_part2_upper_device( n, Ain, lda, d_dinvA, jb, npages);
}


/******************************************************************************/
__global__ void
triple_hgemm64_part1_upper_kernel(
    int n, const __half *Ain, int lda, __half *d_dinvA, int jb, int npages)
{
    triple_hgemm64_part1_upper_device( n, Ain, lda, d_dinvA, jb, npages);
}


/******************************************************************************/
__global__ void
triple_hgemm64_part2_upper_kernel(
    int n, const __half *Ain, int lda, __half *d_dinvA, int jb, int npages)
{
    triple_hgemm64_part2_upper_device( n, Ain, lda, d_dinvA, jb, npages);
}


/******************************************************************************/
__global__ void
triple_hgemm_above64_part1_upper_kernel(
    int n, const __half *Ain, int lda, __half *d_dinvA, int jb, int npages)
{
    triple_hgemm_above64_part1_upper_device( n, Ain, lda, d_dinvA, jb, npages);
}


/******************************************************************************/
__global__ void
triple_hgemm_above64_part2_upper_kernel(
    int n, const __half *Ain, int lda, __half *d_dinvA, int jb, int npages)
{
    triple_hgemm_above64_part2_upper_device( n, Ain, lda, d_dinvA, jb, npages);
}


/******************************************************************************/
__global__ void
triple_hgemm_above64_part3_upper_kernel(
    int n, const __half *Ain, int lda, __half *d_dinvA, int jb, int npages)
{
    triple_hgemm_above64_part3_upper_device( n, Ain, lda, d_dinvA, jb, npages);
}
