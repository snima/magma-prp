/*
    -- MAGMA (version 2.0) --
       Univ. of Tennessee, Knoxville
       Univ. of California, Berkeley
       Univ. of Colorado, Denver
       @date

       @author Nima Sahraneshinsamani (Universitat Jaume I)
       @author Sandra Catalan (Universitat Jaume I)
       @author Jose R. Herrero (Universitat Politecnica de Catalunya)

       @precisions normal z -> s d c
*/

#include "magma_internal.h"

#define PRECISION_z

/******************************************************************************/
// One thread block of N threads factors the whole N-by-N tile without
// pivoting. Data path:
//
//   global memory        registers (thread i)          shared memory
//   dA, N-by-N tile ---> rA[0:N-1] = row i of A
//                        step k = 0, ..., N-1:
//                          thread k:              ---> sx[k:N-1] = row k
//                          threads i > k:         <--- sx
//                            rA[k] /= sx[k]              (multiplier, L)
//                            rA[j] -= rA[k] * sx[j],  j > k
//   dA, L and U     <--- rA
//
// The tile is read and written once; the elimination is done in registers,
// with one barrier before and one after each step.
template<int N>
__global__ void
zgetf2_nopiv_native_kernel(
    magmaDoubleComplex *dA, int ldda,
    magma_int_t *info, int gbstep)
{
    const int tx = threadIdx.x;
    magmaDoubleComplex rA[N];
    __shared__ magmaDoubleComplex sx[N];

    #pragma unroll
    for (int j = 0; j < N; j++) {
        rA[j] = dA[ tx + j * ldda ];
    }

    #pragma unroll
    for (int k = 0; k < N; k++) {
        if (tx == k) {
            #pragma unroll
            for (int j = k; j < N; j++) {
                sx[j] = rA[j];
            }
            if (MAGMA_Z_EQUAL( rA[k], MAGMA_Z_ZERO ) && *info == 0) {
                *info = gbstep + k + 1;
            }
        }
        __syncthreads();

        if (tx > k) {
            // a zero pivot is reported in info; the column is left unscaled
            if ( ! MAGMA_Z_EQUAL( sx[k], MAGMA_Z_ZERO )) {
                rA[k] = MAGMA_Z_DIV( rA[k], sx[k] );
            }
            #pragma unroll
            for (int j = k+1; j < N; j++) {
                rA[j] -= rA[k] * sx[j];
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < N; j++) {
        dA[ tx + j * ldda ] = rA[j];
    }
}


/******************************************************************************/
template<int N>
static magma_int_t
zgetf2_nopiv_native_kernel_driver(
    magma_int_t m,
    magmaDoubleComplex_ptr dA, magma_int_t ldda,
    magma_int_t *dinfo, magma_int_t gbstep,
    magma_queue_t queue )
{
    int ildda = (int)ldda, igbstep = (int)gbstep;
    void *kernel_args[] = {&dA, &ildda, &dinfo, &igbstep};
    cudaError_t e = cudaLaunchKernel(
                        (void*)zgetf2_nopiv_native_kernel<N>,
                        dim3(1), dim3(m), kernel_args, 0, queue->cuda_stream() );
    return (e == cudaSuccess) ? 0 : -100;
}


/***************************************************************************//**
    Purpose
    -------
    ZGETF2_NOPIV_NATIVE_FUSED computes the LU factorization without pivoting
    of a small N-by-N tile A, using a single thread block:
        A = L * U
    where L is unit lower triangular and U is upper triangular.

    This is an internal routine for the native (GPU-only) LU factorizations
    without pivoting. Larger matrices are handled by magma_zgetf2_nopiv_native.

    Arguments
    ---------
    @param[in]
    m       INTEGER
            The number of rows of the tile. Currently, M must equal N.

    @param[in]
    n       INTEGER
            The number of columns of the tile.
            0 <= N <= 64 for real precisions, 0 <= N <= 32 for complex.

    @param[in,out]
    dA      COMPLEX_16 array on the GPU, dimension (LDDA,N).
            On entry, the tile to be factored.
            On exit, the factors L and U; the unit diagonal of L is not stored.

    @param[in]
    ldda    INTEGER
            The leading dimension of the array dA.  LDDA >= max(1,M).

    @param[in,out]
    dinfo   INTEGER, stored on the GPU.
            If dinfo is zero on entry and U(k,k) is exactly zero, it is set to
            gbstep + k (one-based). A nonzero value on entry is not changed.

    @param[in]
    gbstep  INTEGER
            The offset of the tile in the full matrix, used for dinfo.

    @param[in]
    queue   magma_queue_t
            Queue to execute in.

    @return
      -     = 0:  successful launch
      -     < 0:  if -i, the i-th argument had an illegal value, or the
                  kernel could not be launched (-100).

    @ingroup magma_getf2_nopiv
*******************************************************************************/
extern "C" magma_int_t
magma_zgetf2_nopiv_native_fused(
    magma_int_t m, magma_int_t n,
    magmaDoubleComplex_ptr dA, magma_int_t ldda,
    magma_int_t *dinfo, magma_int_t gbstep,
    magma_queue_t queue )
{
    magma_int_t arginfo = 0;
    #if defined(PRECISION_s) || defined(PRECISION_d)
    const magma_int_t max_n = 64;
    #else
    const magma_int_t max_n = 32;
    #endif

    if (m < 0 || m != n) {
        arginfo = -1;
    }
    else if (n > max_n) {
        arginfo = -2;
    }
    else if (ldda < max(1,m)) {
        arginfo = -4;
    }

    if (arginfo != 0) {
        magma_xerbla( __func__, -(arginfo) );
        return arginfo;
    }

    if (n == 0) return 0;

    switch (n) {
        case  1: arginfo = zgetf2_nopiv_native_kernel_driver< 1>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case  2: arginfo = zgetf2_nopiv_native_kernel_driver< 2>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case  3: arginfo = zgetf2_nopiv_native_kernel_driver< 3>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case  4: arginfo = zgetf2_nopiv_native_kernel_driver< 4>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case  5: arginfo = zgetf2_nopiv_native_kernel_driver< 5>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case  6: arginfo = zgetf2_nopiv_native_kernel_driver< 6>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case  7: arginfo = zgetf2_nopiv_native_kernel_driver< 7>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case  8: arginfo = zgetf2_nopiv_native_kernel_driver< 8>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case  9: arginfo = zgetf2_nopiv_native_kernel_driver< 9>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 10: arginfo = zgetf2_nopiv_native_kernel_driver<10>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 11: arginfo = zgetf2_nopiv_native_kernel_driver<11>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 12: arginfo = zgetf2_nopiv_native_kernel_driver<12>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 13: arginfo = zgetf2_nopiv_native_kernel_driver<13>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 14: arginfo = zgetf2_nopiv_native_kernel_driver<14>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 15: arginfo = zgetf2_nopiv_native_kernel_driver<15>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 16: arginfo = zgetf2_nopiv_native_kernel_driver<16>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 17: arginfo = zgetf2_nopiv_native_kernel_driver<17>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 18: arginfo = zgetf2_nopiv_native_kernel_driver<18>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 19: arginfo = zgetf2_nopiv_native_kernel_driver<19>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 20: arginfo = zgetf2_nopiv_native_kernel_driver<20>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 21: arginfo = zgetf2_nopiv_native_kernel_driver<21>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 22: arginfo = zgetf2_nopiv_native_kernel_driver<22>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 23: arginfo = zgetf2_nopiv_native_kernel_driver<23>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 24: arginfo = zgetf2_nopiv_native_kernel_driver<24>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 25: arginfo = zgetf2_nopiv_native_kernel_driver<25>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 26: arginfo = zgetf2_nopiv_native_kernel_driver<26>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 27: arginfo = zgetf2_nopiv_native_kernel_driver<27>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 28: arginfo = zgetf2_nopiv_native_kernel_driver<28>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 29: arginfo = zgetf2_nopiv_native_kernel_driver<29>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 30: arginfo = zgetf2_nopiv_native_kernel_driver<30>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 31: arginfo = zgetf2_nopiv_native_kernel_driver<31>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 32: arginfo = zgetf2_nopiv_native_kernel_driver<32>( m, dA, ldda, dinfo, gbstep, queue ); break;
        #if defined(PRECISION_s) || defined(PRECISION_d)
        case 33: arginfo = zgetf2_nopiv_native_kernel_driver<33>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 34: arginfo = zgetf2_nopiv_native_kernel_driver<34>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 35: arginfo = zgetf2_nopiv_native_kernel_driver<35>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 36: arginfo = zgetf2_nopiv_native_kernel_driver<36>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 37: arginfo = zgetf2_nopiv_native_kernel_driver<37>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 38: arginfo = zgetf2_nopiv_native_kernel_driver<38>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 39: arginfo = zgetf2_nopiv_native_kernel_driver<39>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 40: arginfo = zgetf2_nopiv_native_kernel_driver<40>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 41: arginfo = zgetf2_nopiv_native_kernel_driver<41>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 42: arginfo = zgetf2_nopiv_native_kernel_driver<42>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 43: arginfo = zgetf2_nopiv_native_kernel_driver<43>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 44: arginfo = zgetf2_nopiv_native_kernel_driver<44>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 45: arginfo = zgetf2_nopiv_native_kernel_driver<45>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 46: arginfo = zgetf2_nopiv_native_kernel_driver<46>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 47: arginfo = zgetf2_nopiv_native_kernel_driver<47>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 48: arginfo = zgetf2_nopiv_native_kernel_driver<48>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 49: arginfo = zgetf2_nopiv_native_kernel_driver<49>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 50: arginfo = zgetf2_nopiv_native_kernel_driver<50>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 51: arginfo = zgetf2_nopiv_native_kernel_driver<51>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 52: arginfo = zgetf2_nopiv_native_kernel_driver<52>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 53: arginfo = zgetf2_nopiv_native_kernel_driver<53>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 54: arginfo = zgetf2_nopiv_native_kernel_driver<54>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 55: arginfo = zgetf2_nopiv_native_kernel_driver<55>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 56: arginfo = zgetf2_nopiv_native_kernel_driver<56>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 57: arginfo = zgetf2_nopiv_native_kernel_driver<57>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 58: arginfo = zgetf2_nopiv_native_kernel_driver<58>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 59: arginfo = zgetf2_nopiv_native_kernel_driver<59>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 60: arginfo = zgetf2_nopiv_native_kernel_driver<60>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 61: arginfo = zgetf2_nopiv_native_kernel_driver<61>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 62: arginfo = zgetf2_nopiv_native_kernel_driver<62>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 63: arginfo = zgetf2_nopiv_native_kernel_driver<63>( m, dA, ldda, dinfo, gbstep, queue ); break;
        case 64: arginfo = zgetf2_nopiv_native_kernel_driver<64>( m, dA, ldda, dinfo, gbstep, queue ); break;
        #endif // defined(PRECISION_s) || defined(PRECISION_d)
        default: arginfo = -2;
    }

    return arginfo;
}
