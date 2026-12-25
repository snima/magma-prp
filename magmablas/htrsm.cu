/*
    -- MAGMA (version 2.0) --
       Univ. of Tennessee, Knoxville
       Univ. of California, Berkeley
       Univ. of Colorado, Denver
       @date

       @author Peng Du
       @author Tingxing Dong
       @author Mark Gates
       @author Nima Sahraneshinsamani (Universitat Jaume I)
       @author Sandra Catalan (Universitat Jaume I)
       @author Jose R. Herrero (Universitat Politecnica de Catalunya)

       FP16 version of ztrsm.cu: the gemm calls use magma_hgemm. Unlike
       ztrsm.cu, no diagonal block is inverted: small triangular systems are
       solved in place by substitution, in one kernel, and larger ones by
       recursion; see the comments above htrsm_substitution_kernel and
       htrsm_recursive.
*/
#include <cuda.h>    // for CUDA_VERSION
#include "magma_internal.h"
#include "hgetrf_dynscale.h"
#include "hgetrf_dynscale.cuh"

#if CUDA_VERSION >= 7500 || defined(MAGMA_HAVE_HIP)

// largest triangular system solved by one call of htrsm_substitution_kernel
#define HTRSM_STOP  (64)

// number of unknowns that a thread keeps in registers
#define HTRSM_IB    (16)

// Position of a triangular solve in the block row that is solved with dynamic
// scaling: the unknowns are first, ..., first+k-1 of the ib rows.
typedef struct {
    int ib, first;
} htrsm_rows_t;

/******************************************************************************/
// Solves L*X = alpha*B by substitution, where L is k-by-k lower triangular,
// k <= HTRSM_STOP, and B has nrhs columns. X overwrites B.
//
// Why substitution and not inverted diagonal blocks, as in ztrsm.cu:
// for a unit lower triangular matrix with |l_ij| <= 1, as in LU with partial
// pivoting, the entries of the inverse of a k-by-k block can be as large as
// 2^(k-2). In FP16 (largest value 65504) the inverse can overflow for k >= 18
// although the solution is representable, and before overflow the large
// entries cancel and lose accuracy. Substitution does not form the inverse.
//
// L(i,j) is dL[i*incl_i + j*incl_j], and entry i of right-hand side j is
// dB[i*incb_i + j*incb_j]. With these increments (possibly negative) the
// caller maps all cases of side, uplo and transA to this one.
//
// The sums are accumulated in FP32, and each entry of X is rounded once to
// FP16, before it is used for the next entries.
//
// Each thread solves for one right-hand side, IB unknowns at a time:
//   for ii = 0, IB, 2*IB, ...
//       x = alpha*B(ii:ii+IB-1)                     (registers)
//       x = x - L(ii:ii+IB-1, 0:ii-1) * X(0:ii-1)   (X is read from dB)
//       x = L(ii:ii+IB-1, ii:ii+IB-1) \ x
//       B(ii:ii+IB-1) = x
//
// If DYNSCALE is true, the right-hand sides are scaled if they
// could overflow; see magma_hgetrf_dynscale_trsm_native. The
// test is made before x is stored in FP16. Until then, x is in FP32, where IB
// steps cannot overflow.
template<bool DYNSCALE>
__global__ void
htrsm_substitution_kernel(
        magma_diag_t diag, int k, int nrhs, float alpha,
        const magmaHalf *dL, ptrdiff_t incl_i, ptrdiff_t incl_j,
        magmaHalf       *dB, ptrdiff_t incb_i, ptrdiff_t incb_j,
        htrsm_rows_t rows, magma_hgetrf_dynscale_t state )
{
    // sL is L, padded with the identity to a multiple of IB; the diagonal
    // of sL has the reciprocals of the diagonal of L
    __shared__ float sL[HTRSM_STOP*HTRSM_STOP];
    const int kpad = magma_roundup( k, HTRSM_IB );

    // each thread loads pieces of IB entries of L: row i, columns jj:jj+IB-1
    for (int id = threadIdx.x; id < kpad*(kpad/HTRSM_IB); id += blockDim.x) {
        const int i  = id % kpad;
        const int jj = (id / kpad)*HTRSM_IB;
        float l[HTRSM_IB];
        #pragma unroll
        for (int j = 0; j < HTRSM_IB; j++) {
            l[j] = (i < k && jj+j <= i ? __half2float( dL[ i*incl_i + (jj+j)*incl_j ] ) : MAGMA_S_ZERO);
        }
        #pragma unroll
        for (int j = 0; j < HTRSM_IB; j++) {
            if (i == jj+j) {
                l[j] = (i < k && diag == MagmaNonUnit ? MAGMA_S_ONE / l[j] : MAGMA_S_ONE);
            }
            sL[i + (jj+j)*kpad] = l[j];
        }
    }
    __syncthreads();

    const int jrhs = blockIdx.x*blockDim.x + threadIdx.x;
    if (jrhs >= nrhs) return;
    dB += jrhs*incb_j;

    float bound = 0, sum = 0, step = 1;
    if (DYNSCALE) {
        bound = (rows.first == 0 ? state.dbound[jrhs] : state.drow[jrhs]);
        if (rows.first > 0) {
            sum  = state.dsum[jrhs];
            step = state.dstep[jrhs];
        }
    }

    float x[HTRSM_IB];
    for (int ii = 0; ii < k; ii += HTRSM_IB) {
        #pragma unroll
        for (int i = 0; i < HTRSM_IB; i++) {
            x[i] = (ii+i < k ? alpha * __half2float( dB[ (ii+i)*incb_i ] ) : MAGMA_S_ZERO);
        }

        // update with the unknowns that are already solved, IB at a time, so
        // that a thread does not wait for one load of dB after another
        for (int jj = 0; jj < ii; jj += HTRSM_IB) {
            float xj[HTRSM_IB];
            #pragma unroll
            for (int j = 0; j < HTRSM_IB; j++) {
                xj[j] = __half2float( dB[ (jj+j)*incb_i ] );
            }
            #pragma unroll
            for (int j = 0; j < HTRSM_IB; j++) {
                const float *lj = sL + ii + (jj+j)*kpad;
                #pragma unroll
                for (int i = 0; i < HTRSM_IB; i++) {
                    x[i] -= lj[i] * xj[j];
                }
            }
        }

        // solve with the diagonal block
        #pragma unroll
        for (int j = 0; j < HTRSM_IB; j++) {
            const float *lj = sL + ii + (ii+j)*kpad;
            const float     xj = x[j] * lj[j];
            const magmaHalf hj = __float2half_rn( xj );
            x[j] = (DYNSCALE && __hisinf( hj ) ? xj : __half2float( hj ));
            #pragma unroll
            for (int i = j+1; i < HTRSM_IB; i++) {
                x[i] -= lj[i] * x[j];
            }
            if (! DYNSCALE && ii+j < k) {
                dB[ (ii+j)*incb_i ] = hj;
            }
        }

        if (DYNSCALE) {
            #pragma unroll
            for (int j = 0; j < HTRSM_IB; j++) {
                sum += fabsf( x[j] );
            }
            if (bound + sum > HGETRF_MAX_BLOCK) {
                // replace the bound by the largest entry of the rows that are left
                const int done = ii + HTRSM_IB;
                bound = amax_thread( rows.ib - rows.first - done, dB + done*incb_i, incb_i );
                if (bound + sum > HGETRF_MAX_BLOCK && isfinite( bound + sum )) {
                    // scale the column in the block row, and x
                    const float s = pow2_to_one( bound + sum );
                    scal_thread( rows.ib, s, dB - rows.first*incb_i, incb_i );
                    #pragma unroll
                    for (int j = 0; j < HTRSM_IB; j++) {
                        x[j] *= s;
                    }
                    bound = bound*s + HGETRF_ETA_RANK1;
                    sum   = sum*s + (rows.first + done)*HGETRF_ETA_RANK1;
                    step *= s;
                }
            }
            #pragma unroll
            for (int j = 0; j < HTRSM_IB; j++) {
                if (ii+j < k) dB[ (ii+j)*incb_i ] = __float2half_rn( x[j] );
            }
        }
    }

    if (DYNSCALE) {
        state.drow[jrhs]  = bound;
        state.dsum[jrhs]  = sum;
        state.dstep[jrhs] = step;
    }
}

// Solves op(A)*X = alpha*B or X*op(A) = alpha*B in place by one call of
// htrsm_substitution_kernel, where A is of order at most HTRSM_STOP.
static void htrsm_substitution(
        magma_side_t side, magma_uplo_t uplo, magma_trans_t transA, magma_diag_t diag,
        magma_int_t m, magma_int_t n,
        float alpha,
        magmaHalf_const_ptr dA, magma_int_t ldda,
        magmaHalf_ptr       dB, magma_int_t lddb,
        const htrsm_rows_t *rows, const magma_hgetrf_dynscale_t *state,
        magma_queue_t queue )
{
    const magma_int_t k    = (side == MagmaLeft ? m : n);
    const magma_int_t nrhs = (side == MagmaLeft ? n : m);

    // op(A)*X = B is solved as it is; X*op(A) = B as op(A)^T * X^T = B^T.
    // T is the matrix of the system, T = op(A) or op(A)^T.
    const bool t_is_A  = ((side == MagmaLeft) == (transA == MagmaNoTrans));
    const bool t_lower = ((uplo == MagmaLower) == t_is_A);
    ptrdiff_t inca_i = (t_is_A ? 1 : ldda);
    ptrdiff_t inca_j = (t_is_A ? ldda : 1);
    ptrdiff_t incb_i = (side == MagmaLeft ? 1 : lddb);
    ptrdiff_t incb_j = (side == MagmaLeft ? lddb : 1);

    if (! t_lower) {
        // number the unknowns from last to first; T becomes lower triangular
        dA += (k-1)*(inca_i + inca_j);
        dB += (k-1)*incb_i;
        inca_i = -inca_i;
        inca_j = -inca_j;
        incb_i = -incb_i;
    }

    // one thread for each right-hand side; with few right-hand sides, use small
    // thread blocks, so that the work is spread over more multiprocessors
    const int nthreads = (nrhs <= 512 ? 32 : 128);
    dim3 threads( nthreads );
    dim3 grid( magma_ceildiv( nrhs, nthreads ) );
    if (state == NULL) {
        const htrsm_rows_t no_rows = { 0, 0 };
        const magma_hgetrf_dynscale_t no_state = { NULL, NULL, NULL, NULL, NULL, NULL };
        htrsm_substitution_kernel<false>
            <<< grid, threads, 0, queue->cuda_stream() >>>
            ( diag, k, nrhs, alpha, dA, inca_i, inca_j, dB, incb_i, incb_j, no_rows, no_state );
    }
    else {
        htrsm_substitution_kernel<true>
            <<< grid, threads, 0, queue->cuda_stream() >>>
            ( diag, k, nrhs, alpha, dA, inca_i, inca_j, dB, incb_i, incb_j, *rows, *state );
    }
}

// Solves op(A)*X = alpha*B (side = MagmaLeft) or X*op(A) = alpha*B
// (side = MagmaRight) in place. The triangular matrix is split in two halves:
// one half is solved, the other right-hand side is updated with one
// magma_hgemm, and the other half is solved. If rows and state are not NULL, the
// first unknowns must be solved first, see magma_hgetrf_dynscale_trsm_native.
static void htrsm_recursive(
        magma_side_t side, magma_uplo_t uplo, magma_trans_t transA, magma_diag_t diag,
        magma_int_t m, magma_int_t n,
        float alpha,
        magmaHalf_const_ptr dA, magma_int_t ldda,
        magmaHalf_ptr       dB, magma_int_t lddb,
        const htrsm_rows_t *rows, const magma_hgetrf_dynscale_t *state,
        magma_queue_t queue )
{
    #define dA(i_, j_) (dA + (i_) + (j_)*ldda)
    #define dB(i_, j_) (dB + (i_) + (j_)*lddb)

    // order of A
    const magma_int_t k = (side == MagmaLeft ? m : n);
    if (k <= HTRSM_STOP) {
        htrsm_substitution( side, uplo, transA, diag, m, n, alpha, dA, ldda, dB, lddb, rows, state, queue );
        return;
    }

    const magmaHalf h_alpha   = __float2half_rn( alpha );
    const magmaHalf h_neg_one = __float2half_rn( MAGMA_S_NEG_ONE );

    // split op(A) into 2-by-2 blocks; k1 is a multiple of HTRSM_STOP
    const magma_int_t k1 = magma_roundup( k/2, HTRSM_STOP );
    const magma_int_t k2 = k - k1;
    htrsm_rows_t rows2 = { 0, 0 };  // for the second half
    if (rows != NULL) {
        rows2 = *rows;
        rows2.first += k1;
    }
    const bool notrans = (transA == MagmaNoTrans);
    const bool op_lower = ((uplo == MagmaLower) == notrans);  // op(A) is lower triangular
    magmaHalf_const_ptr opA12 = (notrans ? dA(0, k1) : dA(k1, 0));  // op(A)(0:k1-1, k1:k-1)
    magmaHalf_const_ptr opA21 = (notrans ? dA(k1, 0) : dA(0, k1));  // op(A)(k1:k-1, 0:k1-1)

    if (side == MagmaLeft) {
        if (op_lower) {
            // X1 = op(A11) \ (alpha*B1);  B2 = alpha*B2 - op(A)21*X1;  X2 = op(A22) \ B2
            htrsm_recursive( side, uplo, transA, diag, k1, n, alpha, dA, ldda, dB, lddb, rows, state, queue );
            magma_hgemm( transA, MagmaNoTrans, k2, n, k1, h_neg_one, opA21, ldda, dB, lddb, h_alpha, dB(k1,0), lddb, queue );
            htrsm_recursive( side, uplo, transA, diag, k2, n, MAGMA_S_ONE, dA(k1,k1), ldda, dB(k1,0), lddb, &rows2, state, queue );
        }
        else {
            // X2 first, then X1
            htrsm_recursive( side, uplo, transA, diag, k2, n, alpha, dA(k1,k1), ldda, dB(k1,0), lddb, &rows2, state, queue );
            magma_hgemm( transA, MagmaNoTrans, k1, n, k2, h_neg_one, opA12, ldda, dB(k1,0), lddb, h_alpha, dB, lddb, queue );
            htrsm_recursive( side, uplo, transA, diag, k1, n, MAGMA_S_ONE, dA, ldda, dB, lddb, rows, state, queue );
        }
    }
    else {
        if (! op_lower) {
            // X1 = (alpha*B1) / op(A11);  B2 = alpha*B2 - X1*op(A)12;  X2 = B2 / op(A22)
            htrsm_recursive( side, uplo, transA, diag, m, k1, alpha, dA, ldda, dB, lddb, rows, state, queue );
            magma_hgemm( MagmaNoTrans, transA, m, k2, k1, h_neg_one, dB, lddb, opA12, ldda, h_alpha, dB(0,k1), lddb, queue );
            htrsm_recursive( side, uplo, transA, diag, m, k2, MAGMA_S_ONE, dA(k1,k1), ldda, dB(0,k1), lddb, &rows2, state, queue );
        }
        else {
            // X2 first, then X1
            htrsm_recursive( side, uplo, transA, diag, m, k2, alpha, dA(k1,k1), ldda, dB(0,k1), lddb, &rows2, state, queue );
            magma_hgemm( MagmaNoTrans, transA, m, k1, k2, h_neg_one, dB(0,k1), lddb, opA21, ldda, h_alpha, dB, lddb, queue );
            htrsm_recursive( side, uplo, transA, diag, m, k1, MAGMA_S_ONE, dA, ldda, dB, lddb, rows, state, queue );
        }
    }

    #undef dA
    #undef dB
}


/***************************************************************************//**
    Solves a triangular system in FP16, like magmablas_strsm:
        op(A)*X = alpha*B  or  X*op(A) = alpha*B,
    where alpha is given in float. If A is of order larger than 64, alpha is
    also rounded to FP16, so it must be in the FP16 range.
    The other arguments are the same as in magmablas_strsm.

    X overwrites B. Unlike magmablas_strsm, this routine needs no workspace
    and is asynchronous. As in BLAS, there is no test for singularity: a zero
    on the diagonal of A gives Inf or NaN in X.

    @see magmablas_strsm
    @ingroup magma_trsm
*******************************************************************************/
extern "C" void magmablas_htrsm(
        magma_side_t side, magma_uplo_t uplo, magma_trans_t transA, magma_diag_t diag,
        magma_int_t m, magma_int_t n,
        float alpha,
        magmaHalf_const_ptr dA, magma_int_t ldda,
        magmaHalf_ptr       dB, magma_int_t lddb,
        magma_queue_t queue )
{
    magma_int_t nrowA = (side == MagmaLeft ? m : n);

    magma_int_t info = 0;
    if ( side != MagmaLeft && side != MagmaRight ) {
        info = -1;
    } else if ( uplo != MagmaUpper && uplo != MagmaLower ) {
        info = -2;
    } else if ( transA != MagmaNoTrans && transA != MagmaTrans && transA != MagmaConjTrans ) {
        info = -3;
    } else if ( diag != MagmaUnit && diag != MagmaNonUnit ) {
        info = -4;
    } else if (m < 0) {
        info = -5;
    } else if (n < 0) {
        info = -6;
    } else if (dA == NULL) {
        info = -8;
    } else if (ldda < max(1,nrowA)) {
        info = -9;
    } else if (dB == NULL) {
        info = -10;
    } else if (lddb < max(1,m)) {
        info = -11;
    }

    if (info != 0) {
        magma_xerbla( __func__, -(info) );
        return;
    }

    // quick return if possible.
    if (m == 0 || n == 0) return;
    if (alpha == 0) {
        // X = 0; the bit pattern of FP16 zero is all zeros
        cudaMemset2DAsync( dB, lddb*sizeof(magmaHalf), 0, m*sizeof(magmaHalf), n,
                           queue->cuda_stream() );
        return;
    }

    htrsm_recursive( side, uplo, transA, diag, m, n, alpha, dA, ldda, dB, lddb, NULL, NULL, queue );
}

/***************************************************************************//**
    Same as magmablas_htrsm, with the interface of magmablas_strsm_work.
    No diagonal block is inverted and the system is solved in place in dB:
    the arguments dX, lddx, flag, d_dinvA, and dinvA_length are not used.

    @see magmablas_htrsm
    @ingroup magma_trsm
*******************************************************************************/
extern "C" void magmablas_htrsm_work(
        magma_side_t side, magma_uplo_t uplo, magma_trans_t transA, magma_diag_t diag,
        magma_int_t m, magma_int_t n,
        float alpha,
        magmaHalf_const_ptr dA, magma_int_t ldda,
        magmaHalf_ptr       dB, magma_int_t lddb,
        magmaHalf_ptr       dX, magma_int_t lddx,
        magma_int_t flag,
        magmaHalf_ptr d_dinvA, magma_int_t dinvA_length,
        magma_queue_t queue )
{
    magmablas_htrsm( side, uplo, transA, diag, m, n, alpha, dA, ldda, dB, lddb, queue );
}

/***************************************************************************//**
    Purpose
    -------
    Solves for the block row U12 = L11^{-1} A12 of an LU factorization in FP16,
    with column-wise dynamic scaling. L11 is unit lower triangular with entries
    of absolute value at most 1, so all entries of column c, during the solve,
    are at most
        dbound[c] + sum_i |U12(i,c)|,
    except for rounding. The solve computes the sums, and whenever this bound
    exceeds HGETRF_MAX_BLOCK, it uses the largest entry in the remaining rows of
    A12 in place of dbound[c]. If the bound is still too large, the column is
    multiplied by a power of two, such that the bound is at most 1. So U12 is
    finite, and nothing has to be computed again.

    Only the block row is scaled here. The factor is returned in dstep[c]; the
    other rows are scaled by magma_hgetrf_dynscale_panel_native or
    magma_hgetrf_dynscale_trailing_native.

    @param[in]
    side    magma_side_t
      -     = MagmaLeft:   dB holds A12, and dL holds L11.
      -     = MagmaRight:  dB holds A12^T, and dL holds L11^T.

    @param[in]
    ib      INTEGER
            The order of L11.  IB <= HGETRF_DYNSCALE_NB.

    @param[in]
    n       INTEGER
            The number of columns of A12.

    @param[in]
    dL      HALF array on the GPU, dimension (LDDL,IB).

    @param[in]
    lddl    INTEGER
            The leading dimension of the array dL.

    @param[in,out]
    dB      HALF array on the GPU, dimension (LDDB,N), or (LDDB,IB) if
            SIDE = MagmaRight. On exit, U12 or U12^T.

    @param[in]
    lddb    INTEGER
            The leading dimension of the array dB.

    @param[in,out]
    state   On entry, dbound has bounds for the rows from A12 on.
            On exit, dsum[c] is the sum of the absolute values of column c of
            U12, and dstep[c] is the factor of column c.

    @param[in]
    queue   magma_queue_t
            Queue to execute in.
*******************************************************************************/
extern "C" void
magma_hgetrf_dynscale_trsm_native(
    magma_side_t side, magma_int_t ib, magma_int_t n,
    magmaHalf_const_ptr dL, magma_int_t lddl,
    magmaHalf_ptr       dB, magma_int_t lddb,
    magma_hgetrf_dynscale_t state, magma_queue_t queue )
{
    if (ib <= 0 || n <= 0) return;
    const htrsm_rows_t rows = { (int) ib, 0 };
    if (side == MagmaLeft) {
        htrsm_recursive( MagmaLeft, MagmaLower, MagmaNoTrans, MagmaUnit, ib, n,
                         MAGMA_S_ONE, dL, lddl, dB, lddb, &rows, &state, queue );
    }
    else {
        htrsm_recursive( MagmaRight, MagmaUpper, MagmaNoTrans, MagmaUnit, n, ib,
                         MAGMA_S_ONE, dL, lddl, dB, lddb, &rows, &state, queue );
    }
}

#endif // CUDA_VERSION >= 7500 || defined(MAGMA_HAVE_HIP)
