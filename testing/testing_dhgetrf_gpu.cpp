/*
    -- MAGMA (version 2.0) --
       Univ. of Tennessee, Knoxville
       Univ. of California, Berkeley
       Univ. of Colorado, Denver
       @date

       @author Mark Gates
       @author Nima Sahraneshinsamani (Universitat Jaume I)
       @author Sandra Catalan (Universitat Jaume I)
       @author Jose R. Herrero (Universitat Politecnica de Catalunya)

       Tester for magma_dhgetrf_native, derived from testing_zgetrf_gpu.cpp.
*/
// includes, system
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

// includes, project
#include "flops.h"
#include "magma_v2.h"
#include "magma_lapack.h"
#include "testings.h"


// Initialize matrix to random.
// Having ensures the same ISEED is always used,
// so we can re-generate the identical matrix.
void init_matrix(
    magma_opts &opts,
    magma_int_t m, magma_int_t n,
    double *A, magma_int_t lda )
{
    magma_int_t iseed_save[4];
    for (magma_int_t i = 0; i < 4; ++i) {
        iseed_save[i] = opts.iseed[i];
    }

    magma_generate_matrix( opts, m, n, A, lda );

    // restore iseed
    for (magma_int_t i = 0; i < 4; ++i) {
        opts.iseed[i] = iseed_save[i];
    }
}


// On input, A and ipiv is LU factorization of A. On output, A is overwritten.
// Requires m == n.
// Uses init_matrix() to re-generate original A as needed.
// Generates random RHS b and solves Ax=b.
// Returns residual, |Ax - b| / (n |A| |x|).
double get_residual(
    magma_opts &opts,
    magma_int_t m, magma_int_t n,
    double *A, magma_int_t lda,
    magma_int_t *ipiv )
{
    if ( m != n ) {
        printf( "\nERROR: residual check defined only for square matrices\n" );
        return -1;
    }

    const double c_one     = MAGMA_D_ONE;
    const double c_neg_one = MAGMA_D_NEG_ONE;
    const magma_int_t ione = 1;

    // this seed should be DIFFERENT than used in init_matrix
    // (else x is column of A, so residual can be exactly zero)
    magma_int_t ISEED[4] = {0,0,0,1};
    magma_int_t info = 0;
    double *x, *b;

    // initialize RHS
    TESTING_CHECK( magma_dmalloc_cpu( &x, n ));
    TESTING_CHECK( magma_dmalloc_cpu( &b, n ));
    lapackf77_dlarnv( &ione, ISEED, &n, b );
    blasf77_dcopy( &n, b, &ione, x, &ione );

    // solve Ax = b
    lapackf77_dgetrs( "Notrans", &n, &ione, A, &lda, ipiv, x, &n, &info );
    if (info != 0) {
        printf("lapackf77_dgetrs returned error %lld: %s.\n",
               (long long) info, magma_strerror( info ));
    }

    // reset to original A
    init_matrix( opts, m, n, A, lda );

    // compute r = Ax - b, saved in b
    blasf77_dgemv( "Notrans", &m, &n, &c_one, A, &lda, x, &ione, &c_neg_one, b, &ione );

    // compute residual |Ax - b| / (n*|A|*|x|)
    double norm_x, norm_A, norm_r, work[1];
    norm_A = lapackf77_dlange( "F", &m, &n, A, &lda, work );
    norm_r = lapackf77_dlange( "F", &n, &ione, b, &n, work );
    norm_x = lapackf77_dlange( "F", &n, &ione, x, &n, work );

    //printf( "r=\n" ); magma_dprint( 1, n, b, 1 );

    magma_free_cpu( x );
    magma_free_cpu( b );

    //printf( "r=%.2e, A=%.2e, x=%.2e, n=%lld\n", norm_r, norm_A, norm_x, (long long) n );
    return norm_r / (n * norm_A * norm_x);
}


// On input, LU and ipiv is LU factorization of A. On output, LU is overwritten.
// Works for any m, n.
// Uses init_matrix() to re-generate original A as needed.
// Returns error in factorization, |PA - LU| / (n |A|)
// This allocates 3 more matrices to store A, L, and U.
double get_LU_error(
    magma_opts &opts,
    magma_int_t M, magma_int_t N,
    double *LU, magma_int_t lda,
    magma_int_t *ipiv)
{
    magma_int_t min_mn = min(M,N);
    magma_int_t ione   = 1;
    magma_int_t i, j;
    double alpha = MAGMA_D_ONE;
    double beta  = MAGMA_D_ZERO;
    double *A, *L, *U;
    double work[1], matnorm, residual;

    TESTING_CHECK( magma_dmalloc_cpu( &A, lda*N    ));
    TESTING_CHECK( magma_dmalloc_cpu( &L, M*min_mn ));
    TESTING_CHECK( magma_dmalloc_cpu( &U, min_mn*N ));
    memset( L, 0, M*min_mn*sizeof(double) );
    memset( U, 0, min_mn*N*sizeof(double) );

    // set to original A
    init_matrix( opts, M, N, A, lda );
    lapackf77_dlaswp( &N, A, &lda, &ione, &min_mn, ipiv, &ione);

    // copy LU to L and U, and set diagonal to 1
    lapackf77_dlacpy( MagmaLowerStr, &M, &min_mn, LU, &lda, L, &M      );
    lapackf77_dlacpy( MagmaUpperStr, &min_mn, &N, LU, &lda, U, &min_mn );
    for (j=0; j < min_mn; j++)
        L[j+j*M] = MAGMA_D_MAKE( 1., 0. );

    matnorm = lapackf77_dlange("f", &M, &N, A, &lda, work);

    blasf77_dgemm("N", "N", &M, &N, &min_mn,
                  &alpha, L, &M, U, &min_mn, &beta, LU, &lda);

    for( j = 0; j < N; j++ ) {
        for( i = 0; i < M; i++ ) {
            LU[i+j*lda] = MAGMA_D_SUB( LU[i+j*lda], A[i+j*lda] );
        }
    }
    residual = lapackf77_dlange("f", &M, &N, LU, &lda, work);

    magma_free_cpu( A );
    magma_free_cpu( L );
    magma_free_cpu( U );

    return residual / (matnorm * N);
}


// Factors the m-by-n matrix with 1 on the diagonal and in the last column, and
// -0.9375 below the diagonal, m >= n. The first n-1 pivots are on the diagonal,
// and U(i,n) = 1.9375^(i-1), so for n >= 18 the last column overflows in FP16,
// and no other column. The last size has the most rows for the panel kernel.
// Without dynamic scaling, info has to be 2n: Inf or NaN in column n.
// With dynamic scaling, info has to be 0, the last column has to be finite,
// and U(n,n) correct; the first entries of the column can underflow.
// Returns the number of failures.
int check_overflow( magma_opts &opts )
{
    const magma_int_t sizes[][2] = { {10, 10}, {30, 30}, {60, 60}, {51200, 60} };
    int status = 0;
    for (int k = 0; k < 4; ++k) {
        const magma_int_t m = sizes[k][0], n = sizes[k][1], ldda = magma_roundup( m, 32 );
        magma_int_t *ipiv, info;
        double *A;
        magmaDouble_ptr dA;
        TESTING_CHECK( magma_imalloc_cpu( &ipiv, n ));
        TESTING_CHECK( magma_dmalloc_cpu( &A, m*n ));
        TESTING_CHECK( magma_dmalloc( &dA, ldda*n ));
        for (magma_int_t j = 0; j < n; ++j) {
            for (magma_int_t i = 0; i < m; ++i) {
                A[i + j*m] = (i == j || j == n-1 ? 1 : (i > j ? -0.9375 : 0));
            }
        }
        magma_dsetmatrix( m, n, A, m, dA, ldda, opts.queue );
        if ( opts.version == 1 ) {
            magma_dhgetrf_native( m, n, dA, ldda, ipiv, &info );
        }
        else {
            magma_dhgetrf_expert_native( m, n, dA, ldda, ipiv, opts.nb,
                                         (opts.version == 4 ? MagmaTrue : MagmaFalse), &info );
        }
        magma_dgetmatrix( m, n, dA, ldda, A, m, opts.queue );

        const magma_int_t expected = (opts.version != 5 || n < 18 ? 0 : 2*n);
        bool okay = (info == expected);
        if ( expected == 0 ) {
            for (magma_int_t i = 0; i < m; ++i) {
                okay = okay && isfinite( A[i + (n-1)*m] );
            }
            const double u = pow( 1.9375, n-1 );
            okay = okay && fabs( A[n-1 + (n-1)*m] - u ) < 0.01*u;
        }
        printf( "%% growth matrix, m = %lld, n = %lld: info %lld, expected %lld   %s\n",
                (long long) m, (long long) n, (long long) info, (long long) expected, (okay ? "ok" : "failed") );
        status += ! okay;

        magma_free_cpu( ipiv );
        magma_free_cpu( A );
        magma_free( dA );
    }
    return status;
}


/* ////////////////////////////////////////////////////////////////////////////
   -- Testing dhgetrf
   --version 1: magma_dhgetrf_native (default), checked with the FP16 epsilon
   --version 2: magma_dgetrf_native, for comparison
   --version 3: magma_dgetrf_gpu, for comparison
   --version 4: magma_dhgetrf_expert_native with DYNSCALE = MagmaTrue and
                --nb, checked with the FP16 epsilon
   --version 5: the same as version 4, with DYNSCALE = MagmaFalse
   For versions 1, 4, and 5, -c and -c2 also factor matrices that overflow in FP16.
*/
int main( int argc, char** argv)
{
    TESTING_CHECK( magma_init() );
    magma_print_environment();

    real_Double_t   gflops=0, gpu_perf=0, gpu_time=0, cpu_perf=0, cpu_time=0;
    double          error;
    double *h_A;
    magmaDouble_ptr d_A;
    magma_int_t     *ipiv;
    magma_int_t M, N, n2, lda, ldda, info, min_mn;
    int status = 0;

    magma_opts opts;
    opts.parse_opts( argc, argv );

    // the factors of magma_dhgetrf_native have FP16 accuracy
    const double eps_half = 0.00048828125;  // 2^-11, unit roundoff of FP16
    const bool half = (opts.version == 1 || opts.version == 4 || opts.version == 5);
    double tol = opts.tolerance * (half ? eps_half : lapackf77_dlamch("E"));

    printf("%% version %lld\n", (long long) opts.version );
    if ( half && opts.check ) {
        status += check_overflow( opts );
    }
    if ( opts.check == 2 ) {
        printf("%%   M     N   CPU Gflop/s (sec)   GPU Gflop/s (sec)   |Ax-b|/(N*|A|*|x|)\n");
    }
    else {
        printf("%%   M     N   CPU Gflop/s (sec)   GPU Gflop/s (sec)   |PA-LU|/(N*|A|)\n");
    }
    printf("%%========================================================================\n");
    for( int itest = 0; itest < opts.ntest; ++itest ) {
        for( int iter = 0; iter < opts.niter; ++iter ) {
            M = opts.msize[itest];
            N = opts.nsize[itest];
            min_mn = min(M, N);
            lda    = M;
            n2     = lda*N;
            ldda   = magma_roundup( M, opts.align );  // multiple of 32 by default
            gflops = FLOPS_DGETRF( M, N ) / 1e9;

            TESTING_CHECK( magma_imalloc_cpu( &ipiv, min_mn ));
            TESTING_CHECK( magma_dmalloc_cpu( &h_A,  n2     ));
            TESTING_CHECK( magma_dmalloc( &d_A,  ldda*N ));

            /* =====================================================================
               Performs operation using LAPACK
               =================================================================== */
            if ( opts.lapack ) {
                init_matrix( opts, M, N, h_A, lda );

                cpu_time = magma_wtime();
                lapackf77_dgetrf( &M, &N, h_A, &lda, ipiv, &info );
                cpu_time = magma_wtime() - cpu_time;
                cpu_perf = gflops / cpu_time;
                if (info != 0) {
                    printf("lapackf77_dgetrf returned error %lld: %s.\n",
                           (long long) info, magma_strerror( info ));
                }
            }

            /* ====================================================================
               Performs operation using MAGMA
               =================================================================== */
            init_matrix( opts, M, N, h_A, lda );
            magma_dsetmatrix( M, N, h_A, lda, d_A, ldda, opts.queue );

            gpu_time = magma_wtime();
            if ( opts.version == 1 ) {
                magma_dhgetrf_native( M, N, d_A, ldda, ipiv, &info);
            }
            else if ( opts.version == 2 ) {
                magma_dgetrf_native( M, N, d_A, ldda, ipiv, &info);
            }
            else if ( opts.version == 3 ) {
                magma_dgetrf_gpu( M, N, d_A, ldda, ipiv, &info);
            }
            else if ( opts.version == 4 || opts.version == 5 ) {
                magma_dhgetrf_expert_native( M, N, d_A, ldda, ipiv, opts.nb,
                                             (opts.version == 4 ? MagmaTrue : MagmaFalse), &info);
            }
            else {
                printf( "unknown version %lld\n", (long long) opts.version );
                info = -1;
            }
            gpu_time = magma_wtime() - gpu_time;
            gpu_perf = gflops / gpu_time;
            if (info != 0) {
                printf("magma_dgetrf returned error %lld: %s.\n",
                       (long long) info, magma_strerror( info ));
            }

            /* =====================================================================
               Check the factorization
               =================================================================== */
            if ( opts.lapack ) {
                printf("%5lld %5lld   %7.2f (%7.2f)   %7.2f (%7.2f)",
                       (long long) M, (long long) N, cpu_perf, cpu_time, gpu_perf, gpu_time );
            }
            else {
                printf("%5lld %5lld     ---   (  ---  )   %7.2f (%7.2f)",
                       (long long) M, (long long) N, gpu_perf, gpu_time );
            }
            if ( opts.check == 2 ) {
                magma_dgetmatrix( M, N, d_A, ldda, h_A, lda, opts.queue );
                error = get_residual( opts, M, N, h_A, lda, ipiv );
                printf("   %8.2e   %s\n", error, (error < tol ? "ok" : "failed"));
                status += ! (error < tol);
            }
            else if ( opts.check ) {
                magma_dgetmatrix( M, N, d_A, ldda, h_A, lda, opts.queue );
                error = get_LU_error( opts, M, N, h_A, lda, ipiv );
                printf("   %8.2e   %s\n", error, (error < tol ? "ok" : "failed"));
                status += ! (error < tol);
            }
            else {
                printf("     ---  \n");
            }

            magma_free_cpu( ipiv );
            magma_free_cpu( h_A );
            magma_free( d_A );
            fflush( stdout );
        }
        if ( opts.niter > 1 ) {
            printf( "\n" );
        }
    }


    opts.cleanup();
    TESTING_CHECK( magma_finalize() );
    return status;
}
