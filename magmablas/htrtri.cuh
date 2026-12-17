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

       FP16 version of ztrtri.cuh.

       Definitions used in htrtri_diag.cu htrtri_lower.cu htrtri_upper.cu
*/
#ifndef HTRTRI_H
#define HTRTRI_H

#define PRECISION_s

#include "batched_kernel_param.h"
#if   defined(TRTRI_BATCHED)
#define IB    (STRTRI_BATCHED_BLOCK_SIZE)
#define NB    (STRTRI_BATCHED_NB)
#elif defined(TRTRI_NONBATCHED)
#define IB    (16)
#define NB    (128)
#else
#error "One of {TRTRI_BATCHED, TRTRI_NONBATCHED} must be defined."
#endif


/*
 * haxpy16 computes c += alpha*b, where b and c are 16-element vectors.
 */
    static __device__ void
haxpy16(
        __half alpha,
        const __half * __restrict__ b,
        __half       * __restrict__ c )
{
    c[0]   = __hadd(__hmul(alpha, b[0]),c[0]);
    c[1]   = __hadd(__hmul(alpha, b[1]),c[1]);
    c[2]   = __hadd(__hmul(alpha, b[2]),c[2]);
    c[3]   = __hadd(__hmul(alpha, b[3]),c[3]);
    c[4]   = __hadd(__hmul(alpha, b[4]),c[4]);
    c[5]   = __hadd(__hmul(alpha, b[5]),c[5]);
    c[6]   = __hadd(__hmul(alpha, b[6]),c[6]);
    c[7]   = __hadd(__hmul(alpha, b[7]),c[7]);
    c[8]   = __hadd(__hmul(alpha, b[8]),c[8]);
    c[9]   = __hadd(__hmul(alpha, b[9]),c[9]);
    c[10]   = __hadd(__hmul(alpha, b[10]),c[10]);
    c[11]   = __hadd(__hmul(alpha, b[11]),c[11]);
    c[12]   = __hadd(__hmul(alpha, b[12]),c[12]);
    c[13]   = __hadd(__hmul(alpha, b[13]),c[13]);
    c[14]   = __hadd(__hmul(alpha, b[14]),c[14]);
    c[15]   = __hadd(__hmul(alpha, b[15]),c[15]);

}

// unused -- but nearly identical code throughout htrtri_lower & upper.cu
    static __device__ void
hgemm_kernel_16(
        __half *A, int lda,
        __half *B, int ldb,
        __half *C, int ldc,
        __half alpha, int jb, int tx, int ty)
{
    const __half *Blast = B + jb;
    __shared__ __half sB[16][17];

    // compute NT x 16 block of C
    // each thread computes one 1x16 row, C(id,0:15)
    __half rC[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    __half rA[4];

    do {
        // load 16 x 16 block of B using NX x NY threads
#pragma unroll
        for( int i=0; i < 16; i += blockDim.x ) {
#pragma unroll
            for( int j=0; j < 16; j += blockDim.y ) {
                sB[tx + i][ty + j] = B[i + j*ldb];
            }
        }
        __syncthreads();

        // load NT x 16 block of A; each thread initially loads 1x4 row,
        // then continues loading more elements as axpys are done.
        rA[0] = A[0*lda];
        rA[1] = A[1*lda];
        rA[2] = A[2*lda];
        rA[3] = A[3*lda];

        // axpy:  C(id,:) += A(id,k) * B(k,:) for k=0, ..., 15
        haxpy16( rA[0], &sB[ 0][0], rC );  rA[0] = A[ 4*lda];
        haxpy16( rA[1], &sB[ 1][0], rC );  rA[1] = A[ 5*lda];
        haxpy16( rA[2], &sB[ 2][0], rC );  rA[2] = A[ 6*lda];
        haxpy16( rA[3], &sB[ 3][0], rC );  rA[3] = A[ 7*lda];

        haxpy16( rA[0], &sB[ 4][0], rC );  rA[0] = A[ 8*lda];
        haxpy16( rA[1], &sB[ 5][0], rC );  rA[1] = A[ 9*lda];
        haxpy16( rA[2], &sB[ 6][0], rC );  rA[2] = A[10*lda];
        haxpy16( rA[3], &sB[ 7][0], rC );  rA[3] = A[11*lda];

        haxpy16( rA[0], &sB[ 8][0], rC );  rA[0] = A[12*lda];
        haxpy16( rA[1], &sB[ 9][0], rC );  rA[1] = A[13*lda];
        haxpy16( rA[2], &sB[10][0], rC );  rA[2] = A[14*lda];
        haxpy16( rA[3], &sB[11][0], rC );  rA[3] = A[15*lda];

        haxpy16( rA[0], &sB[12][0], rC );
        haxpy16( rA[1], &sB[13][0], rC );
        haxpy16( rA[2], &sB[14][0], rC );
        haxpy16( rA[3], &sB[15][0], rC );

        // move to next block of A and B
        A += 16*lda;
        B += 16;
        __syncthreads();
    } while( B < Blast );

    // write NT x 16 result; each thread writes one 16x1 row, C(id,0:15)
    for( int i = 0; i < 16; i++ ) {
        C[0] = __hmul(alpha,rC[i]);
        C += ldc;
    }
}

__global__ void
htrtri_diag_lower_kernel(
        magma_diag_t diag, int n, const __half *A, int lda, __half *d_invA);

__global__ void
triple_hgemm16_part1_lower_kernel(
        int n, const __half *Ain, int lda, __half *d_invA, int jb, int npages);

__global__ void
triple_hgemm16_part2_lower_kernel(
        int n, const __half *Ain, int lda, __half *d_invA, int jb, int npages);

__global__ void
triple_hgemm32_part1_lower_kernel(
        int n, const __half *Ain, int lda, __half *d_invA, int jb, int npages);

__global__ void
triple_hgemm32_part2_lower_kernel(
        int n, const __half *Ain, int lda, __half *d_invA, int jb, int npages);

__global__ void
triple_hgemm64_part1_lower_kernel(
        int n, const __half *Ain, int lda, __half *d_invA, int jb, int npages);

__global__ void
triple_hgemm64_part2_lower_kernel(
        int n, const __half *Ain, int lda, __half *d_invA, int jb, int npages);

__global__ void
triple_hgemm_above64_part1_lower_kernel(
        int n, const __half *Ain, int lda, __half *d_invA, int jb, int npages);

__global__ void
triple_hgemm_above64_part2_lower_kernel(
        int n, const __half *Ain, int lda, __half *d_invA, int jb, int npages);

__global__ void
triple_hgemm_above64_part3_lower_kernel(
        int n, const __half *Ain, int lda, __half *d_invA, int jb, int npages);

__global__ void
htrtri_diag_upper_kernel(
        magma_diag_t diag, int n, const __half *A, int lda, __half *d_invA);

__global__ void
triple_hgemm16_part1_upper_kernel(
        int n, const __half *Ain, int lda, __half *d_invA, int jb, int npages);

__global__ void
triple_hgemm16_part2_upper_kernel(
        int n, const __half *Ain, int lda, __half *d_invA, int jb, int npages);

__global__ void
triple_hgemm32_part1_upper_kernel(
        int n, const __half *Ain, int lda, __half *d_invA, int jb, int npages);

__global__ void
triple_hgemm32_part2_upper_kernel(
        int n, const __half *Ain, int lda, __half *d_invA, int jb, int npages);

__global__ void
triple_hgemm64_part1_upper_kernel(
        int n, const __half *Ain, int lda, __half *d_invA, int jb, int npages);

__global__ void
triple_hgemm64_part2_upper_kernel(
        int n, const __half *Ain, int lda, __half *d_invA, int jb, int npages);

__global__ void
triple_hgemm_above64_part1_upper_kernel(
        int n, const __half *Ain, int lda, __half *d_invA, int jb, int npages);

__global__ void
triple_hgemm_above64_part2_upper_kernel(
        int n, const __half *Ain, int lda, __half *d_invA, int jb, int npages);

__global__ void
triple_hgemm_above64_part3_upper_kernel(
        int n, const __half *Ain, int lda, __half *d_invA, int jb, int npages);

#endif // HTRTRI_H
