/*
    -- MAGMA (version 2.0) --
       Univ. of Tennessee, Knoxville
       Univ. of California, Berkeley
       Univ. of Colorado, Denver
       @date

       @author Azzam Haidar
       @author Ahmad Abdelfattah
       @author Nima Sahraneshinsamani (Universitat Jaume I)
       @author Sandra Catalan (Universitat Jaume I)
       @author Jose R. Herrero (Universitat Politecnica de Catalunya)

       FP16 version of magma_zgetf2_native_fused in zgetf2_native_kernel.cu.
*/
#include <cuda.h>    // for CUDA_VERSION
#include "magma_internal.h"
#include "magma_templates.h"
#include "sync.cuh"
#include "atomics.cuh"
#include "batched_kernel_param.h"
#include "hgetrf_dynscale.h"

#if CUDA_VERSION >= 7500 || defined(MAGMA_HAVE_HIP)

/*
    Purpose
    -------
    LU factorization of m-by-n matrix ( m >= n ), with partial pivoting, in FP16.
    Each thread block caches an entire column in register.
    Thread blocks communicate and synchronize through global memory.
    Assumptions:
        1. dA is of size MxN such that N <= M.
        2. Thread block must be 1D, with TX multiple of 32 (warp size)
        3. TX must be >= n
        4. n must be less than the number of SMs on the GPU

    Data path, with one thread block per column of the panel, TX threads
    per block, and NPAGES = ceil(m/TX):

      global memory          thread block b
      dA(:,b) --- read once --> registers rA[0:NPAGES-1]
                                (thread t holds rows t, t+TX, t+2*TX, ...)
      for i = 0, ..., n-1:
        block i:   max |a| of column i: registers -> shared memory
                   (sx, sabs, smax_id) -> first warp -> ipiv[i]
        ipiv[i]    written by block i to global memory (atomic);
                   the other blocks spin on it
        all b:     swap rows i and ipiv[i]-1 in registers, through shared sx
        block i:   scale column i by 1/pivot in registers, write it to dA,
                   then set update_flag[i] in global memory (atomic)
        b > i:     wait for update_flag[i], read column i of L from dA
                   (global memory, through L2), and
                   rA = rA - L(:,i) * U(i,b) in registers
      blocks b < n-1 write their columns to dA at the end.

    Each column is read once from global memory. Column b is written when
    it is scaled (step b), and again at the end, after the row swaps of the
    later steps; the last column is written once. Column i of L is read
    from global memory by all blocks to its right.

    If DYNSCALE is true, each block also keeps, in FP32, a bound c on the entries
    of its column that are not yet factored. Since |L| <= 1, step i gives at
    most (1+u)^2 (c + |U(i,b)|) + 2^-24. If that exceeds HGETRF_MAX_RANK1,
    c is replaced by the largest entry of the column, and if it is still too
    large, the column is multiplied by a power of two before the update. The
    factor is multiplied into dfac[b], and is also applied to the nabove rows
    of the column above the panel. The column is searched only if the first
    test fails, so usually the scaling costs one comparison per step.
    dbound[b] is the bound at entry.
*/

// =============================================================================
// init kernel
__global__ void
hgetf2_native_init_kernel( magma_int_t n, int npages, magma_int_t *ipiv, int* update_flags)
{
    const int tx = threadIdx.x;
    if( tx < n){
        ipiv[ tx ] = 0;
    }
    if( tx < max(n,npages) ){
        update_flags[ tx ] = 0;
    }
}

// =============================================================================
// the main kernel
// __launch_bounds__ limits the registers, such that TX threads per block can
// always be launched; otherwise, the kernels with DYNSCALE and many pages cannot.
template<int TX, int NPAGES, bool DYNSCALE>
__global__ __launch_bounds__(TX) void
hgetf2_native_kernel( magma_int_t m, magma_int_t n,
                      magmaHalf_ptr dA, magma_int_t ldda,
                      volatile magma_int_t *ipiv, int gbstep,
                      volatile int* update_flag,
                      volatile magma_int_t *info,
                      const float *dbound, float *dfac, int nabove)
{
#if defined(MAGMA_HAVE_CUDA) || defined(MAGMA_HAVE_HIP)
    const int tx  = threadIdx.x;
    const int bx = blockIdx.x;
    half rA[NPAGES] = {__float2half(0.0)};
    half rx, rx_max;
    magmaHalf_ptr da = dA;
    int rx_id, max_id, flag = 0;
    half  rx_abs = __float2half ( 0.0), rx_abs_max = __float2half ( 0.0 );
    const int m_ = m-(NPAGES-1)*TX;
    if( bx >= n ) return;

    __shared__ half sx[ TX ];
    __shared__ half sabs[ TX ];
    __shared__ int smax_id[ TX ];
    __shared__ half sreg;

    float bound = (DYNSCALE ? dbound[bx] : 0.0f);
    float fac   = 1.0f;

    // read
    dA += bx * ldda + tx;
    #pragma unroll
    for(int i = 0; i < NPAGES-1; i++){
        rA[i] = dA[ i * TX ];
    }
    if( tx <  m_){
        rA[NPAGES-1] = dA[ (NPAGES-1) * TX ];
    }

    // main loop
    #pragma unroll
    for(magma_int_t i = 0; i < n; i++){
        // isamax and write pivot for the ith thread block
        if(bx == i){
            rx_max     = rx     = (tx < i) ? __float2half(0.0) : rA[0];
            rx_abs_max = rx_abs = __habs(rx);
            max_id = rx_id = tx;
            #pragma unroll
            for(magma_int_t j = 1; j < NPAGES; j++){
                rx = rA[j];
                rx_abs = __habs(rx);
                if ( __hgt(rx_abs  ,rx_abs_max) ){
                    rx_max = rx;
                    rx_abs_max = rx_abs;
                    max_id = j * TX + tx;
                }
            }
            sx[ tx ] = rx_max;
            sabs[ tx ] = rx_abs_max;
            smax_id[ tx ] = max_id;
            __syncthreads();

            // let the first warp do the final reduction step
            if(tx < 32){
                #pragma unroll
                for(magma_int_t j = 0; j < TX; j+= 32){
                    rx     = sx[ j + tx ];
                    rx_abs = sabs[ j + tx ];
                    rx_id  = smax_id[ j + tx ];
                    if ( __hgt(rx_abs  , rx_abs_max) ){
                        rx_max = rx;
                        rx_abs_max = rx_abs;
                        max_id = rx_id;
                    }
                }
                magmablas_syncwarp();
                sx[ tx ] = rx_max;
                sabs[ tx ] = rx_abs_max;
                smax_id[ tx ] = max_id;
                magmablas_syncwarp();
                #pragma unroll
                for(int j = 0; j < 32; j++){
                    rx     = sx[j];
                    rx_abs = sabs[j];
                    rx_id  = smax_id[j];
                    if ( __hgt(rx_abs  , rx_abs_max) ){
                        rx_abs_max = rx_abs;
                        rx_max = rx;
                        max_id = rx_id;
                    }
                }
            }

            if (tx < 32) magmablas_syncwarp();
            if(tx == 0){
                sx[ 0 ] = rx_max;
                sabs[ 0 ] = rx_abs_max;
                smax_id[ 0 ] = max_id;
            }
            __syncthreads();
            rx_max = sx[ 0 ];
            rx_abs_max = sabs[ 0 ];
            max_id = smax_id[ 0 ];
            __syncthreads();

            // A zero column needs no interchange. Keep publishing pivots and
            // update flags so that all columns finish, including singular panels.
            if (__heq(rx_abs_max, __float2half(0.0f))) {
                max_id = i;
                if (tx == 0 && *info == 0) {
                    *info = gbstep + i + 1;
                }
            }
            if (tx == 0) {
                magmablas_iatomic_exchange((magma_int_t*)&ipiv[i], (magma_int_t)(max_id + 1));
            }
        }
        else {
            if (tx == 0) {
                while ((max_id = ipiv[i]) == 0) {}
                smax_id[0] = max_id - 1;
            }
            __syncthreads();
            max_id = smax_id[0];
            __syncthreads();
        }

        // swap
        // swap always happens between page 0 and page x
        // to avoid spilling rA to local memory, we use shared memory
        if( max_id != i){
            // all blocks swap in registers
            // for bx < i, the column is already written in memory,
            // but we have a copy in reg., so continue to swap in reg.,
            // and do one final write to memory
            #pragma unroll
            for(int j = 0; j < NPAGES; j++){
                if( j == (max_id/TX) ){
                    sx[ tx ] = rA[j];
                    __syncthreads();
                    if( tx == i ){
                        half tmp    = sx[ max_id%TX ];
                        sx[ max_id%TX ] = rA[0];
                        rA[0] = tmp;
                    }
                    __syncthreads();
                    if( tx == max_id%TX ){
                        rA[j] = sx[ tx ];
                    }
                    __syncthreads();
                }
            }
        }

        // the ith block does scal
        if(bx == i){
            half reg = __heq(rx_max, __float2half(0.0f)) ? __float2half(1.0f)
                                                        : __hdiv(__float2half(1.0f), rx_max);
            // scal
            // if 1/pivot overflows in FP16, divide instead
            if( tx > i ){
                rA[0] = (__hisinf(reg) ? __hdiv(rA[0], rx_max) : __hmul(reg, rA[0]));
            }
            #pragma unroll
            for(int j = 1; j < NPAGES; j++){
                rA[j] = (__hisinf(reg) ? __hdiv(rA[j], rx_max) : __hmul(reg, rA[j]));
            }
            // write column i to global memory
            #pragma unroll
            for(int j = 0; j < NPAGES-1; j++){
                dA[ j * TX ] = rA[j];
            }
            if( tx <  m_){
                dA[ (NPAGES-1) * TX ] = rA[NPAGES-1];
            }
            __threadfence(); __syncthreads(); // after cuda 9.0, both are needed, not sure why
            if(tx == 0) magmablas_iatomic_exchange( (int *)&update_flag[ i ], 1);
        }

        // thread blocks with ID larger than i perform ger
        __threadfence(); __syncthreads();   // see zgetf2_native_kernel.cu
        if(bx > i){
            if( tx == i ){
                sreg = rA[0];
            }
            // wait for scal
            if( tx == 0){
                flag = 0;
                while( flag == 0 ){
                    flag = update_flag[ i ];
                };
            }
            __syncthreads();

            half reg = sreg;
            if(DYNSCALE){
                const float grow = (1.0f + HGETRF_U16) * (1.0f + HGETRF_U16);
                float next = grow * (bound + fabsf(__half2float(reg))) + HGETRF_ETA_RANK1;
                if(next > HGETRF_MAX_RANK1){
                    // largest entry of the rows below i
                    rx_abs = (tx > i) ? __habs(rA[0]) : __float2half(0.0);
                    #pragma unroll
                    for(int j = 1; j < NPAGES; j++){
                        if( __hgt(__habs(rA[j]), rx_abs) ) rx_abs = __habs(rA[j]);
                    }
                    sabs[ tx ] = rx_abs;
                    __syncthreads();
                    bound = 0.0f;
                    for(int j = 0; j < TX; j++){
                        bound = fmaxf(bound, __half2float(sabs[j]));
                    }
                    __syncthreads();
                    next = grow * (bound + fabsf(__half2float(reg))) + HGETRF_ETA_RANK1;
                    if(next > HGETRF_MAX_RANK1 && isfinite(next)){
                        // scale the column, so that the bound is at most 1
                        int e;
                        frexpf(bound + fabsf(__half2float(reg)), &e);
                        const float s  = ldexpf(1.0f, -e);
                        const half  hs = __float2half(s);   // exact, s >= 2^-17
                        #pragma unroll
                        for(int j = 0; j < NPAGES; j++){
                            rA[j] = __hmul(rA[j], hs);
                        }
                        reg   = __hmul(reg, hs);
                        fac  *= s;
                        bound = bound * s + HGETRF_ETA_RANK1;
                        next  = grow * (bound + fabsf(__half2float(reg))) + HGETRF_ETA_RANK1;
                    }
                }
                bound = next;
            }
            if( NPAGES == 1){
                if(tx > i && tx < m_){
                    rA[0] -= __hmul(da[ i * ldda + tx ], reg);
                }
            }else{
                if(tx > i){
                    rA[0] -= __hmul(da[ i * ldda + tx ], reg);
                }
            }
            #pragma unroll
            for(int j = 1; j < NPAGES-1; j++){
                rA[j] -= __hmul(da[ i * ldda + j * TX + tx ], reg);
            }
            if( NPAGES > 1){
                if( tx < m_ ){
                    rA[ NPAGES-1 ] -= __hmul(da[ i * ldda + (NPAGES-1)*TX + tx ], reg);
                }
            }
        }
    }

    // all blocks write their columns again except the last one
    if( bx < n-1 ){
        #pragma unroll
        for(int i = 0; i < NPAGES-1; i++){
            dA[ i * TX ] = rA[i];
        }
        if( tx <  m_){
            dA[ (NPAGES-1) * TX ] = rA[NPAGES-1];
        }
    }

    if(DYNSCALE && fac != 1.0f){
        // the rows of this column above the panel; dA points to row tx
        for(int i = tx; i < nabove; i += TX){
            dA[ i - nabove - tx ] = __float2half(__half2float(dA[ i - nabove - tx ]) * fac);
        }
        if(tx == 0) dfac[bx] *= fac;
    }

#endif    // MAGMA_HAVE_CUDA || MAGMA_HAVE_HIP
}

/******************************************************************************/
template<int TX, int NPAGES, bool DYNSCALE>
static magma_int_t
hgetf2_native_kernel_driver(
    magma_int_t m, magma_int_t n,
    magmaHalf_ptr dA, magma_int_t ldda,
    magma_int_t *ipiv, int gbstep,
    int *update_flag,
    magma_int_t *info,
    const float *dbound, float *dfac, int nabove,
    magma_int_t shmem, magma_queue_t queue )
{
    dim3 grid(n, 1, 1);
    dim3 threads(TX, 1, 1);
    void *kernel_args[] = {&m, &n, &dA, &ldda, &ipiv, &gbstep, &update_flag, &info,
                           &dbound, &dfac, &nabove};
    cudaError_t e = cudaLaunchKernel(
                        (void*)hgetf2_native_kernel<TX, NPAGES, DYNSCALE>,
                        grid, threads, kernel_args, shmem, queue->cuda_stream() );
    return (e == cudaSuccess) ? 0 : -100;
}

/******************************************************************************/
// Checks the arguments and launches the kernel for the number of pages.
template<bool DYNSCALE>
static magma_int_t
hgetf2_native_fused(
    magma_int_t m, magma_int_t n,
    magmaHalf_ptr dA, magma_int_t ldda,
    magma_int_t *ipiv, magma_int_t gbstep,
    magma_int_t *flags,
    magma_int_t *info,
    const float *dbound, float *dfac, magma_int_t nabove_,
    magma_queue_t queue )
{
    magma_int_t arginfo = 0;
    const magma_int_t ntx = HGETF2_FUSED_NTH;

    if (m < 0 || m < n) {
        arginfo = -1;
    }
    else if (n < 0 || n > min(ntx, magma_getdevice_multiprocessor_count())) {
        arginfo = -2;
    }
    else if (ldda < max(1, m)) {
        arginfo = -4;
    }

    if (arginfo != 0) {
        magma_xerbla( (DYNSCALE ? "magma_hgetf2_native_fused_dynscale" : "magma_hgetf2_native_fused"), -(arginfo) );
        return arginfo;
    }

    if (m == 0 || n == 0) return 0;
    if (m > HGETF2_FUSED_MAX_M) return MAGMA_ERR_NOT_SUPPORTED;

    const magma_int_t npages = magma_ceildiv(m, ntx);
    int igbstep = (int)gbstep;
    int nabove  = (int)nabove_;

    // As a safeguard against more than one block per multiprocessor,
    // each block asks for half of the shared memory per block as dynamic
    // shared memory, in addition to its static shared memory.
    magma_int_t shmem = magma_getdevice_shmem_block() / 2;
    int *update_flag = (int*) flags;    // update_flag is an int, not magma_int_t
    // one variable as the launch size, as in zgetf2_native_kernel.cu (a comma
    // inside <<< >>> is not translated correctly by hipify)
    const magma_int_t max_n_npages = max(n, npages);
    hgetf2_native_init_kernel<<< 1, max_n_npages, 0, queue->cuda_stream() >>>( n, npages, ipiv, update_flag);

    // The case statement covers up to ( HGETF2_FUSED_MAX_M / ntx )
    switch(npages) {
        case   1: arginfo = hgetf2_native_kernel_driver< ntx,   1, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case   2: arginfo = hgetf2_native_kernel_driver< ntx,   2, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case   3: arginfo = hgetf2_native_kernel_driver< ntx,   3, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case   4: arginfo = hgetf2_native_kernel_driver< ntx,   4, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case   5: arginfo = hgetf2_native_kernel_driver< ntx,   5, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case   6: arginfo = hgetf2_native_kernel_driver< ntx,   6, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case   7: arginfo = hgetf2_native_kernel_driver< ntx,   7, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case   8: arginfo = hgetf2_native_kernel_driver< ntx,   8, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case   9: arginfo = hgetf2_native_kernel_driver< ntx,   9, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  10: arginfo = hgetf2_native_kernel_driver< ntx,  10, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  11: arginfo = hgetf2_native_kernel_driver< ntx,  11, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  12: arginfo = hgetf2_native_kernel_driver< ntx,  12, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  13: arginfo = hgetf2_native_kernel_driver< ntx,  13, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  14: arginfo = hgetf2_native_kernel_driver< ntx,  14, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  15: arginfo = hgetf2_native_kernel_driver< ntx,  15, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  16: arginfo = hgetf2_native_kernel_driver< ntx,  16, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  17: arginfo = hgetf2_native_kernel_driver< ntx,  17, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  18: arginfo = hgetf2_native_kernel_driver< ntx,  18, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  19: arginfo = hgetf2_native_kernel_driver< ntx,  19, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  20: arginfo = hgetf2_native_kernel_driver< ntx,  20, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  21: arginfo = hgetf2_native_kernel_driver< ntx,  21, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  22: arginfo = hgetf2_native_kernel_driver< ntx,  22, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  23: arginfo = hgetf2_native_kernel_driver< ntx,  23, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  24: arginfo = hgetf2_native_kernel_driver< ntx,  24, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  25: arginfo = hgetf2_native_kernel_driver< ntx,  25, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  26: arginfo = hgetf2_native_kernel_driver< ntx,  26, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  27: arginfo = hgetf2_native_kernel_driver< ntx,  27, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  28: arginfo = hgetf2_native_kernel_driver< ntx,  28, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  29: arginfo = hgetf2_native_kernel_driver< ntx,  29, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  30: arginfo = hgetf2_native_kernel_driver< ntx,  30, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  31: arginfo = hgetf2_native_kernel_driver< ntx,  31, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  32: arginfo = hgetf2_native_kernel_driver< ntx,  32, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  33: arginfo = hgetf2_native_kernel_driver< ntx,  33, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  34: arginfo = hgetf2_native_kernel_driver< ntx,  34, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  35: arginfo = hgetf2_native_kernel_driver< ntx,  35, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  36: arginfo = hgetf2_native_kernel_driver< ntx,  36, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  37: arginfo = hgetf2_native_kernel_driver< ntx,  37, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  38: arginfo = hgetf2_native_kernel_driver< ntx,  38, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  39: arginfo = hgetf2_native_kernel_driver< ntx,  39, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  40: arginfo = hgetf2_native_kernel_driver< ntx,  40, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  41: arginfo = hgetf2_native_kernel_driver< ntx,  41, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  42: arginfo = hgetf2_native_kernel_driver< ntx,  42, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  43: arginfo = hgetf2_native_kernel_driver< ntx,  43, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  44: arginfo = hgetf2_native_kernel_driver< ntx,  44, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  45: arginfo = hgetf2_native_kernel_driver< ntx,  45, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  46: arginfo = hgetf2_native_kernel_driver< ntx,  46, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  47: arginfo = hgetf2_native_kernel_driver< ntx,  47, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  48: arginfo = hgetf2_native_kernel_driver< ntx,  48, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  49: arginfo = hgetf2_native_kernel_driver< ntx,  49, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  50: arginfo = hgetf2_native_kernel_driver< ntx,  50, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  51: arginfo = hgetf2_native_kernel_driver< ntx,  51, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  52: arginfo = hgetf2_native_kernel_driver< ntx,  52, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  53: arginfo = hgetf2_native_kernel_driver< ntx,  53, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  54: arginfo = hgetf2_native_kernel_driver< ntx,  54, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  55: arginfo = hgetf2_native_kernel_driver< ntx,  55, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  56: arginfo = hgetf2_native_kernel_driver< ntx,  56, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  57: arginfo = hgetf2_native_kernel_driver< ntx,  57, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  58: arginfo = hgetf2_native_kernel_driver< ntx,  58, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  59: arginfo = hgetf2_native_kernel_driver< ntx,  59, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  60: arginfo = hgetf2_native_kernel_driver< ntx,  60, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  61: arginfo = hgetf2_native_kernel_driver< ntx,  61, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  62: arginfo = hgetf2_native_kernel_driver< ntx,  62, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  63: arginfo = hgetf2_native_kernel_driver< ntx,  63, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  64: arginfo = hgetf2_native_kernel_driver< ntx,  64, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  65: arginfo = hgetf2_native_kernel_driver< ntx,  65, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  66: arginfo = hgetf2_native_kernel_driver< ntx,  66, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  67: arginfo = hgetf2_native_kernel_driver< ntx,  67, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  68: arginfo = hgetf2_native_kernel_driver< ntx,  68, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  69: arginfo = hgetf2_native_kernel_driver< ntx,  69, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  70: arginfo = hgetf2_native_kernel_driver< ntx,  70, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  71: arginfo = hgetf2_native_kernel_driver< ntx,  71, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  72: arginfo = hgetf2_native_kernel_driver< ntx,  72, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  73: arginfo = hgetf2_native_kernel_driver< ntx,  73, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  74: arginfo = hgetf2_native_kernel_driver< ntx,  74, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  75: arginfo = hgetf2_native_kernel_driver< ntx,  75, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  76: arginfo = hgetf2_native_kernel_driver< ntx,  76, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  77: arginfo = hgetf2_native_kernel_driver< ntx,  77, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  78: arginfo = hgetf2_native_kernel_driver< ntx,  78, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  79: arginfo = hgetf2_native_kernel_driver< ntx,  79, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  80: arginfo = hgetf2_native_kernel_driver< ntx,  80, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  81: arginfo = hgetf2_native_kernel_driver< ntx,  81, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  82: arginfo = hgetf2_native_kernel_driver< ntx,  82, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  83: arginfo = hgetf2_native_kernel_driver< ntx,  83, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  84: arginfo = hgetf2_native_kernel_driver< ntx,  84, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  85: arginfo = hgetf2_native_kernel_driver< ntx,  85, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  86: arginfo = hgetf2_native_kernel_driver< ntx,  86, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  87: arginfo = hgetf2_native_kernel_driver< ntx,  87, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  88: arginfo = hgetf2_native_kernel_driver< ntx,  88, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  89: arginfo = hgetf2_native_kernel_driver< ntx,  89, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  90: arginfo = hgetf2_native_kernel_driver< ntx,  90, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  91: arginfo = hgetf2_native_kernel_driver< ntx,  91, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  92: arginfo = hgetf2_native_kernel_driver< ntx,  92, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  93: arginfo = hgetf2_native_kernel_driver< ntx,  93, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  94: arginfo = hgetf2_native_kernel_driver< ntx,  94, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  95: arginfo = hgetf2_native_kernel_driver< ntx,  95, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  96: arginfo = hgetf2_native_kernel_driver< ntx,  96, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  97: arginfo = hgetf2_native_kernel_driver< ntx,  97, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  98: arginfo = hgetf2_native_kernel_driver< ntx,  98, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case  99: arginfo = hgetf2_native_kernel_driver< ntx,  99, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        case 100: arginfo = hgetf2_native_kernel_driver< ntx, 100, DYNSCALE>( m, n, dA, ldda, ipiv, igbstep, update_flag, info, dbound, dfac, nabove, shmem, queue ); break;
        default: arginfo = MAGMA_ERR_NOT_SUPPORTED;
    }
    return arginfo;
}


/***************************************************************************//**
    Purpose
    -------
    magma_hgetf2_native_fused computes the LU factorization with partial
    pivoting of an M-by-N panel A in FP16, M >= N, with a single kernel.
    It is the FP16 counterpart of magma_sgetf2_native_fused, and is used for
    the panels of magma_dgetrf_mpf_native.

    The kernel uses one thread block per column, and the blocks synchronize
    through global memory, so all N blocks must be resident on the GPU at
    the same time. The caller must make sure that no other kernel runs
    concurrently with it (see magma_hgetrf_recpanel_native).

    Arguments
    ---------
    @param[in]
    m       INTEGER
            The number of rows of the panel A.  N <= M <= HGETF2_FUSED_MAX_M.

    @param[in]
    n       INTEGER
            The number of columns of the panel A.
            0 <= N <= min(HGETF2_FUSED_NTH, number of multiprocessors).

    @param[in,out]
    dA      HALF array on the GPU, dimension (LDDA,N).
            On entry, the M-by-N panel to be factored.
            On exit, the factors L and U from the factorization A = P*L*U;
            the unit diagonal elements of L are not stored.

    @param[in]
    ldda    INTEGER
            The leading dimension of the array dA.  LDDA >= max(1,M).

    @param[out]
    ipiv    INTEGER array on the GPU, dimension (N).
            The pivot indices, relative to the panel (one-based).

    @param[in]
    gbstep  INTEGER
            The offset of the panel in the full matrix, used for info.

    @param
    flags   INTEGER array on the GPU, dimension (max(N, ceil(M/HGETF2_FUSED_NTH))).
            Workspace for the synchronization among the thread blocks.

    @param[in,out]
    info    INTEGER, stored on the GPU.
            If info is zero on entry and column k of the panel has no
            nonzero pivot candidate, it is set to gbstep + k (one-based).

    @param[in]
    queue   magma_queue_t
            Queue to execute in.

    @return
      -     = 0:  successful launch
      -     < 0:  if -i, the i-th argument had an illegal value,
                  or the kernel could not be launched (-100).
      -     MAGMA_ERR_NOT_SUPPORTED: M > HGETF2_FUSED_MAX_M.

    @ingroup magma_getf2
*******************************************************************************/
extern "C" magma_int_t
magma_hgetf2_native_fused(
    magma_int_t m, magma_int_t n,
    magmaHalf_ptr dA, magma_int_t ldda,
    magma_int_t *ipiv, magma_int_t gbstep,
    magma_int_t *flags,
    magma_int_t *info, magma_queue_t queue )
{
    return hgetf2_native_fused<false>( m, n, dA, ldda, ipiv, gbstep, flags, info,
                                       NULL, NULL, 0, queue );
}


/***************************************************************************//**
    Purpose
    -------
    The same as magma_hgetf2_native_fused, with column-wise dynamic scaling
    before each rank-1 update: a column that could exceed HGETRF_MAX_RANK1 is
    first multiplied by a power of two. The first arguments are the same.

    @param[in]
    dbound  REAL array on the GPU, dimension (N).
            dbound[c] is a bound on the absolute values of column c.

    @param[in,out]
    dfac    REAL array on the GPU, dimension (N).
            dfac[c] is multiplied by the factor applied to column c.

    @param[in]
    nabove  INTEGER
            The number of rows stored above dA in the same columns, that are
            multiplied by the same factors.

    @see magma_hgetf2_native_fused
    @ingroup magma_getf2
*******************************************************************************/
extern "C" magma_int_t
magma_hgetf2_native_fused_dynscale(
    magma_int_t m, magma_int_t n,
    magmaHalf_ptr dA, magma_int_t ldda,
    magma_int_t *ipiv, magma_int_t gbstep,
    magma_int_t *flags,
    magma_int_t *info,
    const float *dbound, float *dfac, magma_int_t nabove,
    magma_queue_t queue )
{
    return hgetf2_native_fused<true>( m, n, dA, ldda, ipiv, gbstep, flags, info,
                                      dbound, dfac, nabove, queue );
}

#endif // CUDA_VERSION >= 7500 || defined(MAGMA_HAVE_HIP)
