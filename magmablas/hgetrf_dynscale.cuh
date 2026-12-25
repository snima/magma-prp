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

       Device functions for the column-wise dynamic scaling in the FP16 LU
       factorization; see control/hgetrf_dynscale.h.
*/
#ifndef HGETRF_DYNSCALE_CUH
#define HGETRF_DYNSCALE_CUH

// entries of a column that a thread loads at once, to not wait for each of them
#define DYNSCALE_NLOAD  (16)

// Power of two s such that x*s is in (0.5, 1], for finite x > 0.
static __device__ __inline__ float pow2_to_one( float x )
{
    int e;
    const float f = frexpf( x, &e );
    return ldexpf( 1.0f, (f == 0.5f ? 1 - e : -e) );
}

// max that keeps NaN
static __device__ __inline__ float max_nan( float a, float b )
{
    return (a > b || a != a) ? a : b;
}

// Largest absolute value of x(0:n-1), with increment incx, by one thread.
static __device__ __inline__ float
amax_thread( int n, const magmaHalf *x, ptrdiff_t incx )
{
    float amax = 0, a[DYNSCALE_NLOAD];
    for (int i = 0; i < n; i += DYNSCALE_NLOAD) {
        #pragma unroll
        for (int l = 0; l < DYNSCALE_NLOAD; l++) {
            a[l] = (i+l < n ? fabsf( __half2float( x[(i+l)*incx] )) : 0.0f);
        }
        #pragma unroll
        for (int l = 0; l < DYNSCALE_NLOAD; l++) {
            amax = max_nan( a[l], amax );
        }
    }
    return amax;
}

// Multiplies x(0:n-1), with increment incx, by s, by one thread.
static __device__ __inline__ void
scal_thread( int n, float s, magmaHalf *x, ptrdiff_t incx )
{
    float a[DYNSCALE_NLOAD];
    for (int i = 0; i < n; i += DYNSCALE_NLOAD) {
        #pragma unroll
        for (int l = 0; l < DYNSCALE_NLOAD; l++) {
            a[l] = (i+l < n ? __half2float( x[(i+l)*incx] ) : 0.0f);
        }
        #pragma unroll
        for (int l = 0; l < DYNSCALE_NLOAD; l++) {
            if (i+l < n) x[(i+l)*incx] = __float2half( a[l] * s );
        }
    }
}

// Records that column c is multiplied by s.
static __device__ __inline__ void
record_factor( int c, float s, const magma_hgetrf_dynscale_t &state )
{
    if (state.dfac   != NULL) state.dfac[c]   *= s;
    if (state.dscale != NULL) state.dscale[c] *= s;
}

#endif // HGETRF_DYNSCALE_CUH
