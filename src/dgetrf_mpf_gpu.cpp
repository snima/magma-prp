/*
    -- MAGMA (version 2.5.4) --
    Univ. of Tennessee, Knoxville
    Univ. of California, Berkeley
    Univ. of Colorado, Denver
    @date October 2020

    @author Stan Tomov
    @author Mark Gates
    @author Nima Sahraneshinsamani
    @note   Mixed-Precision Panel Factorization (MPF) developed under the supervision and with
            conceptual contributions from Prof. José R. Herrero.

*/

#include "magma_internal.h"

/***************************************************************************//**
    Purpose
    -------
    DGETRF_MPF computes an LU factorization of a general M-by-N matrix A
    using Mixed-Precision Panel Factorization (MPF) with low-precision (FP16) panel pivoting.

    The factorization has the form
        A = P * L * U
    where P is a permutation matrix, L is lower triangular with unit
    diagonal elements (lower trapezoidal if m > n), and U is upper
    triangular (upper trapezoidal if m < n).

    This is the right-looking Level 3 BLAS version of the algorithm.

    Notes (Pre-Pivoted LU / LMIX)
    -----------------------------
    For each panel, a half-precision (FP16) copy (dAPH) is factored on the GPU
    to determine the pivot permutation P, which is then applied to the FP64
    matrix. The FP64 panel factorization then proceeds without pivoting
    (magma_dgetf2_nopiv_native + magma_dtrsm), followed by the FP64 trailing
    matrix update.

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
            On exit, the factors L and U from the factorization A = P*L*U;
            the unit diagonal elements of L are not stored.

    @param[in]
    ldda    INTEGER
            The leading dimension of the array A.  LDDA >= max(1,M).

    @param[out]
    ipiv    INTEGER array, dimension (min(M,N))
            The pivot indices; for 1 <= i <= min(M,N), row i of the matrix
            was interchanged with row IPIV(i).

    @param[out]
    info    INTEGER
            = 0: successful exit
            < 0: if INFO = -i, the i-th argument had an illegal value
                 or another error occurred (e.g., memory allocation failed).
            > 0: if INFO = i, U(i,i) is exactly zero.

    @param[in]
    mode    magma_mode_t
            = MagmaNative:  GPU-only mode.
            = MagmaHybrid:  Hybrid CPU/GPU mode.

    @ingroup magma_getrf
*******************************************************************************/
extern "C" magma_int_t
magma_dgetrf_mpf_gpu_expert(
    magma_int_t m, magma_int_t n,
    magmaDouble_ptr dA, magma_int_t ldda,
    magma_int_t* ipiv,
    magma_int_t* info, magma_mode_t mode )
{
#ifdef HAVE_clBLAS
    #define  dA(i_, j_) dA,  (dA_offset  + (i_)       + (j_)*ldda)
    #define dAT(i_, j_) dAT, (dAT_offset + (i_)*lddat + (j_))
    #define dAP(i_, j_) dAP, (             (i_)          + (j_)*maxm)
    #define dAPH(i_, j_) dAPH, (            (i_)          + (j_)*maxm)
#else
    #define  dA(i_, j_) (dA  + (i_)       + (j_)*ldda)
    #define dAT(i_, j_) (dAT + (i_)*lddat + (j_))
    #define dAP(i_, j_) (dAP + (i_)       + (j_)*maxm)
    #define dAPH(i_, j_) (dAPH + (i_)     + (j_)*maxm)
#endif

    const double c_one     = MAGMA_D_ONE;
    const double c_neg_one = MAGMA_D_NEG_ONE;

    magma_int_t iinfo = 0, nb = 0;
    magma_int_t maxm = 0, maxn = 0, minmn = 0, liwork = 0;
    magma_int_t i = 0, j = 0, jb = 0, rows = 0, lddat = 0, ldwork = 0;

    magmaDouble_ptr dAT = NULL;
    magmaDouble_ptr dAP = NULL;
    magmaHalf_ptr   dAPH = NULL;

    double*      work = NULL;   // hybrid (pinned host)
    magma_int_t* diwork = NULL; // native (device int workspace)
    magma_int_t* dipiv = NULL;
    magma_int_t* dipivinfo = NULL;
    magma_int_t* dinfo = NULL;

    magmaHalf_ptr d_dinvA_buf = NULL;
    magmaHalf_ptr dX_buf      = NULL;

    magma_queue_t queues[3] = { NULL, NULL, NULL };
    magma_event_t events[5] = { NULL, NULL, NULL, NULL, NULL };
    // events[0]: queues[2] trailing update done
    // events[1]: queues[1] dtranspose_dp2hp done
    // events[2]: queues[0] hgetrf_recpanel + adjust_ipiv done
    // events[3]: queues[1] dgetf2_nopiv(A00) + dtranspose(A00) done
    // events[4]: queues[0] panel lower dtrsm + dtranspose done

    /* Check arguments */
    *info = 0;
    if (m < 0) {
        *info = -1;
    }
    else if (n < 0) {
        *info = -2;
    }
    else if (ldda < max(1, m)) {
        *info = -4;
    }

    if (*info != 0) {
        magma_xerbla(__func__, -(*info));
        return *info;
    }

    /* Quick return if possible */
    if (m == 0 || n == 0) {
        return *info;
    }

    /* Function Body */
    minmn = min(m, n);
    nb    = (mode == MagmaHybrid)
              ? magma_get_dgetrf_nb(m, n)
              : magma_get_dgetrf_native_nb(m, n);

    magma_device_t cdev;
    magma_getdevice(&cdev);
    magma_queue_create(cdev, &queues[0]);
    magma_queue_create(cdev, &queues[1]);
    magma_queue_create(cdev, &queues[2]);

    for (int e = 0; e < 5; ++e) {
        magma_event_create_untimed(&events[e]);
    }

    if (mode == MagmaNative) {
        // Allocate buffers for hgetrf_recpanel_buf_native (mixed-precision panel path).
        magma_int_t lddx_buf          = magma_roundup(nb, 32);
        magma_int_t size_x_buf        = lddx_buf * nb;
        magma_int_t dinvA_length_buf  = magma_roundup(nb, 128) * 128;

        magma_int_t rc1 = magma_malloc((void**)&d_dinvA_buf, dinvA_length_buf * sizeof(magmaHalf));
        magma_int_t rc2 = magma_malloc((void**)&dX_buf,      size_x_buf       * sizeof(magmaHalf));

        if (rc1 != MAGMA_SUCCESS || rc2 != MAGMA_SUCCESS || d_dinvA_buf == NULL || dX_buf == NULL) {
            *info = MAGMA_ERR_DEVICE_ALLOC;
            goto cleanup;
        }

        liwork = m + minmn + 1;
        if (MAGMA_SUCCESS != magma_imalloc(&diwork, liwork)) {
            *info = MAGMA_ERR_DEVICE_ALLOC;
            goto cleanup;
        }

        dipivinfo = diwork;          // size = m
        dipiv     = dipivinfo + m;   // size = minmn
        dinfo     = dipiv + minmn;   // size = 1
        magma_memset_async(dinfo, 0, sizeof(magma_int_t), queues[0]);
    }

    /* Blocked mixed-precision MPF factorization */
    {
        maxm = magma_roundup(m, 32);
        maxn = magma_roundup(n, 32);

        if (MAGMA_SUCCESS != magma_dmalloc(&dAP, nb*maxm)) {
            *info = MAGMA_ERR_DEVICE_ALLOC;
            goto cleanup;
        }

        if (MAGMA_SUCCESS != magma_malloc((void**)&dAPH, nb*maxm*sizeof(magmaHalf))) {
            *info = MAGMA_ERR_DEVICE_ALLOC;
            goto cleanup;
        }

        // Square matrices can be done in place; rectangular requires copy to transpose.
        if (m == n) {
            dAT   = dA;
            lddat = ldda;
            magmablas_dtranspose_inplace(m, dAT(0,0), lddat, queues[0]);
        }
        else {
            lddat = maxn; // N-by-M
            if (MAGMA_SUCCESS != magma_dmalloc(&dAT, lddat*maxm)) {
                *info = MAGMA_ERR_DEVICE_ALLOC;
                goto cleanup;
            }
            magmablas_dtranspose(m, n, dA(0,0), ldda, dAT(0,0), lddat, queues[0]);
        }
        magma_queue_sync(queues[0]); // finish transpose

        ldwork = maxm;
        if (mode == MagmaHybrid) {
            // Must be pinned host memory for *_async transfers.
            if (MAGMA_SUCCESS != magma_malloc_pinned((void**)&work, (size_t)ldwork*nb*sizeof(double))) {
                *info = MAGMA_ERR_HOST_ALLOC;
                goto cleanup;
            }
        }

        for (j = 0; j < minmn; j += nb) {

            rows = m - j;

            if (mode == MagmaHybrid) {
                // Get j-th panel from device: transpose into dAP
                magmablas_dtranspose(nb, rows, dAT(j,j), lddat, dAP(0,0), maxm, queues[1]);
                magma_queue_sync(queues[1]);
                magma_dgetmatrix_async(rows, nb, dAP(0,0), maxm, work, ldwork, queues[0]);
            }
            else {
                // Fused transpose + FP64->FP16 conversion directly into dAPH
                magmablas_dtranspose_dp2hp(nb, rows, dAT(j,j), lddat, dAPH(0,0), maxm, queues[1]);
                magma_event_record(events[1], queues[1]);
            }

            if (j > 0) {
                if (mode == MagmaNative) {
                    magma_queue_wait_event(queues[2], events[3]);
                }
                magma_dtrsm(
                    MagmaRight, MagmaUpper, MagmaNoTrans, MagmaUnit,
                    n-(j+nb), nb,
                    c_one, dAT(j-nb, j-nb), lddat,
                           dAT(j-nb, j+nb), lddat, queues[2] );

                if (mode == MagmaNative) {
                    magma_queue_wait_event(queues[2], events[4]);
                }
                magma_dgemm(
                    MagmaNoTrans, MagmaNoTrans,
                    n-(j+nb), rows, nb,
                    c_neg_one, dAT(j-nb, j+nb), lddat,
                               dAT(j,    j-nb), lddat,
                    c_one,     dAT(j,    j+nb), lddat, queues[2] );

                magma_event_record(events[0], queues[2]);
            }

            if (mode == MagmaHybrid) {
                // CPU panel factorization
                magma_queue_sync(queues[0]); // wait to get work
                lapackf77_dgetrf(&rows, &nb, work, &ldwork, ipiv+j, &iinfo);
                if (*info == 0 && iinfo > 0) {
                    *info = iinfo + j;
                }

                // Send j-th panel to device
                magma_dsetmatrix_async(rows, nb, work, ldwork, dAP, maxm, queues[0]);

                for (i = j; i < j + nb; ++i) {
                    ipiv[i] += j;
                }
                magmablas_dlaswp(n, dAT(0,0), lddat, j+1, j+nb, ipiv, 1, queues[1]);

                magma_queue_sync(queues[0]); // wait to set dAP
                magmablas_dtranspose(rows, nb, dAP(0,0), maxm, dAT(j,j), lddat, queues[1]);
            }
            else {
                // FP16 panel pivoting on queues[0] (overlaps with queues[2] trailing update)
                magma_queue_wait_event(queues[0], events[1]);
                magma_hgetrf_recpanel_work_native(
                    rows, nb, dAPH(0,0), maxm,
                    dipiv+j, dipivinfo, dinfo, j,
                    d_dinvA_buf, dX_buf,
                    queues[0], queues[1] );

                adjust_ipiv(dipiv+j, nb, j, queues[0]);
                magma_event_record(events[2], queues[0]);

                // Apply pivots on GPU after both FP16 pivot list and trailing update are ready
                magma_queue_wait_event(queues[1], events[2]);
                if (j > 0) {
                    magma_queue_wait_event(queues[1], events[0]);
                }

#ifdef SWP_CHUNK
                magma_igetvector(nb, dipiv+j, 1, ipiv+j, 1, queues[1]);
                magmablas_dlaswp(n, dAT(0,0), lddat, j+1, j+nb, ipiv, 1, queues[1]);
#else
                magma_dlaswp_columnserial(n, dAT(0,0), lddat, j+1, j+nb, dipiv, queues[1]);
#endif

                // Factor diagonal block A0,0 on queues[1]
                magmablas_dtranspose(nb, rows, dAT(j,j), lddat, dAP(0,0), maxm, queues[1]);
                magma_dgetf2_nopiv_native(nb, nb, dAP(0,0), maxm, dinfo, 0, queues[1]);
                magmablas_dtranspose(nb, nb, dAP(0,0), maxm, dAT(j,j), lddat, queues[1]);
                magma_event_record(events[3], queues[1]);

                // Custom LA: update lower panel (A1,0, A2,0) on queues[0] in parallel with top DTRSM on queues[1]
                if (rows > nb) {
                    magma_queue_wait_event(queues[0], events[3]);
                    magma_dtrsm(
                        MagmaRight, MagmaUpper, MagmaNoTrans, MagmaNonUnit,
                        rows-nb, nb,
                        c_one, dAP(0, 0), maxm,
                               dAP(nb,0), maxm, queues[0] );
                    magmablas_dtranspose(rows-nb, nb, dAP(nb,0), maxm, dAT(j+nb,j), lddat, queues[0]);
                    magma_event_record(events[4], queues[0]);
                }
                else {
                    magma_event_record(events[4], queues[1]);
                }
            }

            // Next panel update
            if (mode == MagmaHybrid) {
                magma_queue_wait_event(queues[1], events[0]);
            }

            if (j + nb < minmn - nb) {
                magma_dtrsm(
                    MagmaRight, MagmaUpper, MagmaNoTrans, MagmaUnit,
                    nb, nb,
                    c_one, dAT(j, j   ), lddat,
                           dAT(j, j+nb), lddat, queues[1] );

                if (mode == MagmaNative) {
                    magma_queue_wait_event(queues[1], events[4]);
                }
                magma_dgemm(
                    MagmaNoTrans, MagmaNoTrans,
                    nb, m-(j+nb), nb,
                    c_neg_one, dAT(j,    j+nb), lddat,
                               dAT(j+nb, j   ), lddat,
                    c_one,     dAT(j+nb, j+nb), lddat, queues[1] );
            }
            else {
                magma_dtrsm(
                    MagmaRight, MagmaUpper, MagmaNoTrans, MagmaUnit,
                    n-(j+nb), nb,
                    c_one, dAT(j, j   ), lddat,
                           dAT(j, j+nb), lddat, queues[1] );

                if (mode == MagmaNative) {
                    magma_queue_wait_event(queues[1], events[4]);
                }
                magma_dgemm(
                    MagmaNoTrans, MagmaNoTrans,
                    n-(j+nb), m-(j+nb), nb,
                    c_neg_one, dAT(j,    j+nb), lddat,
                               dAT(j+nb, j   ), lddat,
                    c_one,     dAT(j+nb, j+nb), lddat, queues[1] );
            }
        }

        jb = min(m-j, n-j);
        if (jb > 0) {
            rows = m - j;

            magmablas_dtranspose(jb, rows, dAT(j,j), lddat, dAP(0,0), maxm, queues[1]);

            if (mode == MagmaHybrid) {
                magma_dgetmatrix(rows, jb, dAP(0,0), maxm, work, ldwork, queues[1]);

                lapackf77_dgetrf(&rows, &jb, work, &ldwork, ipiv+j, &iinfo);
                if (*info == 0 && iinfo > 0) {
                    *info = iinfo + j;
                }

                for (i = j; i < j + jb; ++i) {
                    ipiv[i] += j;
                }

                magma_dsetmatrix(rows, jb, work, ldwork, dAP(0,0), maxm, queues[1]);
            }
            else {
                magmablas_convert_dp2hp(rows, jb, dAP(0,0), maxm, dAPH(0,0), maxm, queues[1]);

                magma_hgetrf_recpanel_work_native(
                    rows, jb, dAPH(0,0), maxm,
                    dipiv+j, dipivinfo, dinfo, j,
                    d_dinvA_buf, dX_buf,
                    queues[1], queues[0] );

                adjust_ipiv(dipiv+j, jb, j, queues[1]);

#ifdef SWP_CHUNK
                magma_igetvector(jb, dipiv+j, 1, ipiv+j, 1, queues[1]);
                magmablas_dlaswp(n, dAT(0,0), lddat, j+1, j+jb, ipiv, 1, queues[1]);
#else
                magma_dlaswp_columnserial(n, dAT(0,0), lddat, j+1, j+jb, dipiv, queues[1]);
#endif

                magmablas_dtranspose(jb, rows, dAT(j,j), lddat, dAP(0,0), maxm, queues[1]);

                magma_dgetf2_nopiv_native(jb, jb, dAP(0,0), maxm, dinfo, 0, queues[1]);

                magma_dtrsm(
                    MagmaRight, MagmaUpper, MagmaNoTrans, MagmaNonUnit,
                    rows-jb, jb,
                    c_one, dAP(0, 0), maxm,
                           dAP(jb,0), maxm, queues[1] );
            }

            magmablas_dtranspose(rows, jb, dAP(0,0), maxm, dAT(j,j), lddat, queues[1]);

            magma_dtrsm(
                MagmaRight, MagmaUpper, MagmaNoTrans, MagmaUnit,
                n-j-jb, jb,
                c_one, dAT(j, j),    lddat,
                       dAT(j, j+jb), lddat, queues[1] );
        }

        if (mode == MagmaNative) {
#ifndef SWP_CHUNK
            magma_igetvector(minmn, dipiv, 1, ipiv, 1, queues[1]);
#endif
        }

        // Undo transpose
        if (m == n) {
            magmablas_dtranspose_inplace(m, dAT(0,0), lddat, queues[1]);
        }
        else {
            magmablas_dtranspose(n, m, dAT(0,0), lddat, dA(0,0), ldda, queues[1]);
        }
    }

cleanup:
    // Destroy events
    for (int e = 0; e < 5; ++e) {
        if (events[e] != NULL) magma_event_destroy(events[e]);
    }

    // Destroy queues
    if (queues[0] != NULL) magma_queue_destroy(queues[0]);
    if (queues[1] != NULL) magma_queue_destroy(queues[1]);
    if (queues[2] != NULL) magma_queue_destroy(queues[2]);

    // Free device buffers
    if (dAP  != NULL) magma_free(dAP);
    if (dAPH != NULL) magma_free(dAPH);

    if (m != n && dAT != NULL) {
        magma_free(dAT);
    }

    if (d_dinvA_buf != NULL) magma_free(d_dinvA_buf);
    if (dX_buf      != NULL) magma_free(dX_buf);

    // Free mode-specific workspace
    if (mode == MagmaHybrid) {
        if (work != NULL) magma_free_pinned(work);
    }
    else {
        if (diwork != NULL) magma_free(diwork);
    }

    #undef dA
    #undef dAT
    #undef dAP
    #undef dAPH

    return *info;
} /* magma_dgetrf_mpf_gpu_expert */

/***************************************************************************//**
    magma_dgetrf_mpf_gpu_expert with mode = MagmaHybrid.
    Computation is hybrid, part on CPU (panels), part on GPU (matrix updates).
    @see magma_dgetrf_mpf_gpu_expert
    @ingroup magma_getrf
*******************************************************************************/
extern "C" magma_int_t
magma_dgetrf_mpf_gpu(
    magma_int_t m, magma_int_t n,
    magmaDouble_ptr dA, magma_int_t ldda,
    magma_int_t* ipiv,
    magma_int_t* info )
{
    magma_dgetrf_mpf_gpu_expert(m, n, dA, ldda, ipiv, info, MagmaHybrid);
    return *info;
} /* magma_dgetrf_mpf_gpu */

/***************************************************************************//**
    magma_dgetrf_mpf_gpu_expert with mode = MagmaNative.
    Computation is done only on the GPU, not on the CPU.
    @see magma_dgetrf_mpf_gpu_expert
    @ingroup magma_getrf
*******************************************************************************/
extern "C" magma_int_t
magma_dgetrf_mpf_native(
    magma_int_t m, magma_int_t n,
    magmaDouble_ptr dA, magma_int_t ldda,
    magma_int_t* ipiv,
    magma_int_t* info )
{
    magma_dgetrf_mpf_gpu_expert(m, n, dA, ldda, ipiv, info, MagmaNative);
    return *info;
} /* magma_dgetrf_mpf_native */
