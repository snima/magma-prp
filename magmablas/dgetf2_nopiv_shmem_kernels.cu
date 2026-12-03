/*
    -- MAGMA (version 2.10.0) --
       Univ. of Tennessee, Knoxville
       Univ. of California, Berkeley
       Univ. of Colorado, Denver
       @date 2024

       @author Nima Sahraneshinsamani
       @note   Developed under the supervision and with conceptual contributions
               from Prof. José R. Herrero.
*/

#include "magma_internal.h"
#include "batched_kernel_param.h"

#define PRECISION_d

/******************************************************************************/
template<int N>
__device__ void
dscal_dger_bl3_shmem_device(
    int m, int step,
    magmaDouble_ptr dA, int lda,
    magma_int_t *info, int gbstep)
{
    const int tx  = threadIdx.x;
    const int gtx = blockIdx.x * blockDim.x + tx;
    if ((*info) != 0 || gtx >= m) return;

    double rA[N];
    double reg;
    __shared__ double s_y[N + 1];

    #pragma unroll
    for (int i = 0; i < N; i++) {
        rA[i] = dA[gtx + i * lda];
    }

    #pragma unroll
    for (int i = 0; i < N; i++) {
        if (gtx == i) {
            #pragma unroll
            for (int j = gtx; j < N; j++) {
                s_y[j] = rA[j];
            }
        }
        __syncthreads();

        reg = MAGMA_D_DIV(MAGMA_D_ONE, s_y[i]);
        if (gtx > i) {
            rA[i] *= reg;
            #pragma unroll
            for (int j = i + 1; j < N; j++) {
                rA[j] -= rA[i] * s_y[j];
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < N; i++) {
        dA[gtx + i * lda] = rA[i];
    }
}

/******************************************************************************/
template<int N>
__global__ void
dscal_dger_2d_kernel_native(
    int m, int step,
    magmaDouble_ptr dA, int lda,
    magma_int_t *info, int gbstep)
{
    dscal_dger_bl3_shmem_device<N>(m, step, dA, lda, info, gbstep);
}

/******************************************************************************/
extern "C" magma_int_t
magma_dscal_dger_nopiv_native(
    magma_int_t m, magma_int_t n, magma_int_t step,
    magmaDouble_ptr dA, magma_int_t lda,
    magma_int_t *info, magma_int_t gbstep,
    magma_queue_t queue)
{
    /*
       Specialized shared-memory kernel for no-pivoting LU factorization
       of a small diagonal block (up to 64x64).
    */
    if (n == 0 || m == 0) return 0;
    if (n > 64 || m > MAX_NTHREADS) {
        fprintf(stderr, "%s m=%lld n=%lld not supported (max m=%d, max n=64)\n",
                __func__, (long long) m, (long long) n, MAX_NTHREADS);
        return -15;
    }

    const int tbx = m;
    dim3 threads(tbx, 1, 1);
    dim3 grid(magma_ceildiv(m, tbx), 1, 1);
    cudaStream_t stream = queue->cuda_stream();

    switch (n) {
        #define CASE_N(K) case K: dscal_dger_2d_kernel_native<K><<<grid, threads, 0, stream>>>(m, step, dA, lda, info, gbstep); break
        CASE_N( 1); CASE_N( 2); CASE_N( 3); CASE_N( 4);
        CASE_N( 5); CASE_N( 6); CASE_N( 7); CASE_N( 8);
        CASE_N( 9); CASE_N(10); CASE_N(11); CASE_N(12);
        CASE_N(13); CASE_N(14); CASE_N(15); CASE_N(16);
        CASE_N(17); CASE_N(18); CASE_N(19); CASE_N(20);
        CASE_N(21); CASE_N(22); CASE_N(23); CASE_N(24);
        CASE_N(25); CASE_N(26); CASE_N(27); CASE_N(28);
        CASE_N(29); CASE_N(30); CASE_N(31); CASE_N(32);
        CASE_N(33); CASE_N(34); CASE_N(35); CASE_N(36);
        CASE_N(37); CASE_N(38); CASE_N(39); CASE_N(40);
        CASE_N(41); CASE_N(42); CASE_N(43); CASE_N(44);
        CASE_N(45); CASE_N(46); CASE_N(47); CASE_N(48);
        CASE_N(49); CASE_N(50); CASE_N(51); CASE_N(52);
        CASE_N(53); CASE_N(54); CASE_N(55); CASE_N(56);
        CASE_N(57); CASE_N(58); CASE_N(59); CASE_N(60);
        CASE_N(61); CASE_N(62); CASE_N(63); CASE_N(64);
        #undef CASE_N
        default:
            return -15;
    }
    return 0;
}
