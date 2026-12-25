/*
    -- MAGMA (version 2.0) --
       Univ. of Tennessee, Knoxville
       Univ. of California, Berkeley
       Univ. of Colorado, Denver
       @date

       @author Nima Sahraneshinsamani (Universitat Jaume I)
       @author Jose I. Aliaga (Universitat Jaume I)
       @author Sandra Catalan (Universitat Jaume I)
       @author Jose R. Herrero (Universitat Politecnica de Catalunya)

       Internal interface for the column-wise dynamic scaling in the FP16 LU
       factorization of magma_dhgetrf_expert_native. The method is Algorithm 5
       (predictive pre-update scaling) of:
       N. Sahraneshinsamani, J. I. Aliaga, S. Catalan, and J. R. Herrero,
       "Pivoting and Scaling Policies for Half-Precision LU Factorization,"
       ACM Transactions on Mathematical Software, 2026.
       https://doi.org/10.1145/3872852
*/
#ifndef HGETRF_DYNSCALE_H
#define HGETRF_DYNSCALE_H

#include "magma_internal.h"

// A column is scaled if the bound on its entries after the next update exceeds
// these values, for a rank-1 update, and for a block update.
#define HGETRF_MAX_RANK1        (60000.0f)
#define HGETRF_MAX_BLOCK        (32768.0f)

// Largest rank of a block update for which HGETRF_MAX_BLOCK is safe:
// (1 + 2^-11)^(1024+6) * 32768 < 65504.
#define HGETRF_DYNSCALE_NB      (1024)

// Unit roundoff of FP16, and bounds of the absolute (underflow) errors of a
// rank-1 update and of a block update of rank at most HGETRF_DYNSCALE_NB.
#define HGETRF_U16              (4.8828125e-4f)     // 2^-11
#define HGETRF_ETA_RANK1        (5.9604645e-8f)     // 2^-24
#define HGETRF_ETA_BLOCK        (1.6e-4f)

// State of the scaling, for a set of columns. All arrays are on the GPU, with
// one entry per column.
typedef struct {
    float  *dbound;     // bound on |entries| in the rows not yet factored
    float  *dsum;       // sum of |U(i,c)| over the rows of the current block row
    float  *drow;       // bound on |entries| in the rows of the current block
                        // row that are not solved yet, without the updates in dsum
    float  *dstep;      // factor of the last triangular solve, not yet applied to
                        // dbound and to the rows outside of the block row
    float  *dfac;       // multiplied by the factors applied to the column, or NULL
    double *dscale;     // the same in FP64, or NULL
} magma_hgetrf_dynscale_t;

// The state for the columns from column c on.
static inline magma_hgetrf_dynscale_t
magma_hgetrf_dynscale_offset( magma_hgetrf_dynscale_t s, magma_int_t c )
{
    s.dbound += c;
    s.dsum   += c;
    s.drow   += c;
    s.dstep  += c;
    if (s.dfac   != NULL) s.dfac   += c;
    if (s.dscale != NULL) s.dscale += c;
    return s;
}

#ifdef __cplusplus
extern "C" {
#endif

// in htrsm.cu
void
magma_hgetrf_dynscale_trsm_native(
    magma_side_t side, magma_int_t ib, magma_int_t n,
    magmaHalf_const_ptr dL, magma_int_t lddl,
    magmaHalf_ptr       dB, magma_int_t lddb,
    magma_hgetrf_dynscale_t state, magma_queue_t queue );

// in hgetrf_dynscale.cu
void
magma_hgetrf_dynscale_panel_native(
    magma_int_t m, magma_int_t n, magma_int_t k, magma_int_t ib,
    magmaHalf_ptr dA, magma_int_t ldda,
    magma_hgetrf_dynscale_t state, magma_queue_t queue );

void
magma_hgetrf_dynscale_trailing_native(
    magma_int_t m, magma_int_t n, magma_int_t k, magma_int_t ib,
    magmaHalf_ptr dAT, magma_int_t lddat,
    float *dwork,
    magma_hgetrf_dynscale_t state, magma_queue_t queue );

void
magma_hgetrf_dynscale_bounds_native(
    magma_int_t m, magma_int_t n,
    magmaHalf_const_ptr dAT, magma_int_t lddat,
    float *dwork,
    magma_hgetrf_dynscale_t state, magma_queue_t queue );

void
magma_hgetrf_scale_columns_native(
    magma_int_t m, magma_int_t n,
    magmaHalf_ptr dAT, magma_int_t lddat,
    const float *dfac, double *dscale, float *dbound, magma_queue_t queue );

// in hgetf2_native_kernel.cu
magma_int_t
magma_hgetf2_native_fused_dynscale(
    magma_int_t m, magma_int_t n,
    magmaHalf_ptr dA, magma_int_t ldda,
    magma_int_t *ipiv, magma_int_t gbstep,
    magma_int_t *flags,
    magma_int_t *info,
    const float *dbound, float *dfac, magma_int_t nabove,
    magma_queue_t queue );

// in hgetrf_panel_native.cpp
magma_int_t
magma_hgetrf_recpanel_dynscale_native(
    magma_int_t m, magma_int_t n,
    magmaHalf_ptr dA, magma_int_t ldda,
    magma_int_t *dipiv, magma_int_t *dipivinfo,
    magma_int_t *dinfo, magma_int_t gbstep,
    magma_hgetrf_dynscale_t state, magma_queue_t queue );

#ifdef __cplusplus
}
#endif

#endif // HGETRF_DYNSCALE_H
