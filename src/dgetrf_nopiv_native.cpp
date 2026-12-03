/*
    -- MAGMA (version 2.5.4) --
       Univ. of Tennessee, Knoxville
       Univ. of California, Berkeley
       Univ. of Colorado, Denver
       @date October 2020

       @author Nima Sahraneshinsamani
       @note   Developed under the supervision and with conceptual contributions
               from Prof. José R. Herrero.
*/
#include "magma_internal.h"
#include "magma_lapack.h"

/***************************************************************************//**
    Purpose
    -------
    DGETRF_NVP_GPU_EXPERT computes an LU factorization of a general M-by-N
    matrix A without pivoting on the GPU.

    The factorization has the form
        A = L * U
    where L is lower triangular with unit diagonal elements (lower trapezoidal
    if m > n), and U is upper triangular (upper trapezoidal if m < n).

    This is the right-looking Level 3 BLAS blocked version using native GPU
    no-pivoting panel factorization (magma_dgetf2_nopiv_native).

    Arguments
    ---------
    @param[in]
    m       INTEGER
            The number of rows of the matrix A.  M >= 0.

    @param[in]
    n       INTEGER
            The number of columns of the matrix A.  N >= 0.

    @param[in,out]
    dA      DOUBLE PRECISION array on the GPU, dimension (LDDA,N).
            On entry, the M-by-N matrix to be factored.
            On exit, the factors L and U from the factorization A = L*U;
            the unit diagonal elements of L are not stored.

    @param[in]
    ldda    INTEGER
            The leading dimension of the array A.  LDDA >= max(1,M).

    @param[in]
    P_A     DOUBLE PRECISION array on the GPU (reserved/optional workspace).

    @param[out]
    info    INTEGER
            = 0: successful exit
            < 0: if INFO = -i, the i-th argument had an illegal value
                 or another error occurred, such as memory allocation failed.

    @param[in]
    mode    magma_mode_t
            = MagmaNative: Factorize dA using GPU-only mode.

    @ingroup magma_getrf
*******************************************************************************/
extern "C" magma_int_t
magma_dgetrf_nopiv_native_expert(
    magma_int_t m, magma_int_t n,
    magmaDouble_ptr dA, magma_int_t ldda,
    magma_int_t *info, magma_mode_t mode)
{
#ifdef HAVE_clBLAS
    #define dA(i_, j_) dA, (dA_offset + (i_) + (j_)*ldda)
#else
    #define dA(i_, j_) (dA + (i_) + (j_)*ldda)
#endif

    const double c_one     = MAGMA_D_ONE;
    const double c_neg_one = MAGMA_D_NEG_ONE;

    magma_int_t j = 0, nb, minmn;
    magma_int_t *dinfo = NULL;
    magma_queue_t queues[2] = { NULL, NULL };
    magma_event_t events[3] = { NULL, NULL, NULL };

    *info = 0;
    if (m < 0) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (ldda < max(1, m)) {
        *info = -4;
    }
    if (*info != 0) {
        magma_xerbla(__func__, -(*info));
        return *info;
    }

    if (m == 0 || n == 0) {
        return *info;
    }

    minmn = min(m, n);
    nb = magma_get_dgetrf_native_nb(m, n);

    magma_device_t cdev;
    magma_getdevice(&cdev);
    magma_queue_create(cdev, &queues[0]);
    magma_queue_create(cdev, &queues[1]);
    magma_event_create_untimed(&events[0]);
    magma_event_create_untimed(&events[1]);
    magma_event_create_untimed(&events[2]);

    if (mode == MagmaNative) {
        if (MAGMA_SUCCESS != magma_imalloc(&dinfo, 1)) {
            *info = MAGMA_ERR_DEVICE_ALLOC;
            goto cleanup;
        }
        magma_memset_async(dinfo, 0, sizeof(magma_int_t), queues[0]);
    }

    for (j = 0; j < minmn; j += nb) {
        magma_int_t ib = min(nb, minmn - j);
        magma_dgetf2_nopiv_native(ib, ib, dA(j, j), ldda, dinfo, 0, queues[0]);
        magma_event_record(events[0], queues[0]); // ev_diag

        magma_int_t rem_m = m - (j + ib);
        magma_int_t rem_n = n - (j + ib);

        if (rem_m > 0) {
            magma_dtrsm(MagmaRight, MagmaUpper, MagmaNoTrans, MagmaNonUnit,
                        rem_m, ib, c_one, dA(j, j), ldda,
                        dA(j + ib, j), ldda, queues[0]);
            magma_event_record(events[2], queues[0]); // ev_l
        }

        if (rem_n > 0) {
            magma_queue_wait_event(queues[1], events[0]);
            magma_dtrsm(MagmaLeft, MagmaLower, MagmaNoTrans, MagmaUnit,
                        ib, rem_n, c_one, dA(j, j), ldda,
                        dA(j, j + ib), ldda, queues[1]);
            magma_event_record(events[1], queues[1]); // ev_u
        }

        if (rem_m > 0 && rem_n > 0) {
            magma_int_t next_ib = min(nb, minmn - (j + ib));
            magma_int_t rest_n  = rem_n - next_ib;

            // Lookahead panel GEMM on queues[0] (waits on ev_u)
            magma_queue_wait_event(queues[0], events[1]);
            magma_dgemm(MagmaNoTrans, MagmaNoTrans,
                        rem_m, next_ib, ib,
                        c_neg_one, dA(j + ib, j), ldda,
                                   dA(j, j + ib), ldda,
                        c_one,     dA(j + ib, j + ib), ldda, queues[0]);

            // Trailing GEMM on queues[1] (waits on ev_l)
            if (rest_n > 0) {
                magma_queue_wait_event(queues[1], events[2]);
                magma_dgemm(MagmaNoTrans, MagmaNoTrans,
                            rem_m, rest_n, ib,
                            c_neg_one, dA(j + ib, j), ldda,
                                       dA(j, j + ib + next_ib), ldda,
                            c_one,     dA(j + ib, j + ib + next_ib), ldda, queues[1]);
            }
        }
    }

    magma_queue_sync(queues[0]);
    magma_queue_sync(queues[1]);

cleanup:
    magma_event_destroy(events[0]);
    magma_event_destroy(events[1]);
    magma_event_destroy(events[2]);
    if (queues[0] != NULL) {
        magma_queue_destroy(queues[0]);
    }
    if (queues[1] != NULL) {
        magma_queue_destroy(queues[1]);
    }
    if (dinfo != NULL) {
        magma_free(dinfo);
    }

    #undef dA
    return *info;
} /* magma_dgetrf_nopiv_native_expert */


/***************************************************************************//**
    magma_dgetrf_nopiv_native_expert with mode = MagmaNative.
    Computation is done only on the GPU, not on the CPU.
    @see magma_dgetrf_nopiv_native_expert
    @ingroup magma_getrf
*******************************************************************************/
extern "C" magma_int_t
magma_dgetrf_nopiv_native(
    magma_int_t m, magma_int_t n,
    magmaDouble_ptr dA, magma_int_t ldda,
    magma_int_t *info)
{
    magma_dgetrf_nopiv_native_expert(m, n, dA, ldda, info, MagmaNative);
    return *info;
} /* magma_dgetrf_nopiv_native */
