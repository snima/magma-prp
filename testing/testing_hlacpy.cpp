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
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

#include "magma_v2.h"
#include "magma_lapack.h"
#include "testings.h"

int main( int argc, char** argv )
{
    TESTING_CHECK( magma_init() );
    magma_print_environment();

    real_Double_t gbytes, gpu_perf, gpu_time, cpu_perf, cpu_time;
    float error, work[1];
    float *h_A, *h_B, *h_R;
    magmaFloat_ptr d_As, d_Bs;
    magmaHalf_ptr d_A, d_B;
    magma_int_t M, N, size, lda, ldda, ldb, lddb, info;
    magma_int_t ione = 1;
    magma_int_t ISEED[4] = {0, 0, 0, 1};
    int status = 0;

    magma_opts opts;
    opts.parse_opts( argc, argv );

    magma_uplo_t uplo[] = { MagmaLower, MagmaUpper, MagmaFull };

    printf("%% uplo      M     N   CPU GByte/s (ms)    GPU GByte/s (ms)    error\n");
    printf("%%======================================================================\n");
    for ( int itest = 0; itest < opts.ntest; ++itest ) {
      for ( int iuplo = 0; iuplo < 3; ++iuplo ) {
        for ( int iter = 0; iter < opts.niter; ++iter ) {
            M = opts.msize[itest];
            N = opts.nsize[itest];
            lda  = M;
            ldb  = M;
            ldda = magma_roundup( M, opts.align );
            lddb = magma_roundup( M, opts.align );
            if ( uplo[iuplo] == MagmaFull ) {
                gbytes = sizeof(magmaHalf) * 2.0 * M * N / 1e9;
            } else {
                gbytes = sizeof(magmaHalf) * 1.0 * M * N / 1e9;
            }

            TESTING_CHECK( magma_smalloc_cpu( &h_A, lda * N ) );
            TESTING_CHECK( magma_smalloc_cpu( &h_B, ldb * N ) );
            TESTING_CHECK( magma_smalloc_cpu( &h_R, ldb * N ) );
            TESTING_CHECK( magma_smalloc( &d_As, ldda * N ) );
            TESTING_CHECK( magma_smalloc( &d_Bs, lddb * N ) );
            TESTING_CHECK( magma_malloc( (void**)&d_A, ldda * N * sizeof(magmaHalf) ) );
            TESTING_CHECK( magma_malloc( (void**)&d_B, lddb * N * sizeof(magmaHalf) ) );

            size = lda * N;
            lapackf77_slarnv( &ione, ISEED, &size, h_A );
            // Round inputs to exact FP16 representable values via GPU round-trip
            magma_ssetmatrix( M, N, h_A, lda, d_As, ldda, opts.queue );
            magmablas_slag2h( M, N, d_As, ldda, d_A, ldda, &info, opts.queue );
            magmablas_hlag2s( M, N, d_A, ldda, d_As, ldda, opts.queue );
            magma_sgetmatrix( M, N, d_As, ldda, h_A, lda, opts.queue );

            lapackf77_slarnv( &ione, ISEED, &size, h_B );
            magma_ssetmatrix( M, N, h_B, ldb, d_Bs, lddb, opts.queue );
            magmablas_slag2h( M, N, d_Bs, lddb, d_B, lddb, &info, opts.queue );
            magmablas_hlag2s( M, N, d_B, lddb, d_Bs, lddb, opts.queue );
            magma_sgetmatrix( M, N, d_Bs, lddb, h_B, ldb, opts.queue );
            magma_queue_sync( opts.queue );

            cpu_time = magma_wtime();
            lapackf77_slacpy( lapack_uplo_const(uplo[iuplo]), &M, &N, h_A, &lda, h_B, &ldb );
            cpu_time = magma_wtime() - cpu_time;
            cpu_perf = gbytes / cpu_time;

            magma_queue_sync( opts.queue );
            gpu_time = magma_wtime();
            magmablas_hlacpy( uplo[iuplo], M, N, d_A, ldda, d_B, lddb, opts.queue );
            magma_queue_sync( opts.queue );
            gpu_time = magma_wtime() - gpu_time;
            gpu_perf = gbytes / gpu_time;

            magmablas_hlag2s( M, N, d_B, lddb, d_Bs, lddb, opts.queue );
            magma_sgetmatrix( M, N, d_Bs, lddb, h_R, ldb, opts.queue );
            magma_queue_sync( opts.queue );

            float neg_one = -1.0f;
            size = ldb * N;
            blasf77_saxpy( &size, &neg_one, h_B, &ione, h_R, &ione );
            error = lapackf77_slange( "F", &M, &N, h_R, &ldb, work );

            bool ok = (error == 0.0f);
            status += !ok;
            printf("%-6s %5lld %5lld   %7.2f (%7.2f)   %7.2f (%7.2f)   %8.2e  %s\n",
                   lapack_uplo_const(uplo[iuplo]), (long long)M, (long long)N,
                   cpu_perf, cpu_time * 1000.0,
                   gpu_perf, gpu_time * 1000.0,
                   error, (ok ? "ok" : "failed"));

            magma_free_cpu( h_A );
            magma_free_cpu( h_B );
            magma_free_cpu( h_R );
            magma_free( d_As );
            magma_free( d_Bs );
            magma_free( d_A );
            magma_free( d_B );
            fflush( stdout );
        }
        if ( opts.niter > 1 ) printf("\n");
      }
      printf("\n");
    }

    opts.cleanup();
    TESTING_CHECK( magma_finalize() );
    return status;
}
