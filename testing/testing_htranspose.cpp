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

    real_Double_t gbytes, gpu_perf, gpu_time, gpu_perf2 = 0, gpu_time2 = 0, cpu_perf, cpu_time;
    float error, error2, work[1];
    float *h_A, *h_B, *h_R;
    magmaFloat_ptr d_As, d_Bs;
    magmaHalf_ptr d_A, d_B;
    magma_int_t M, N, size, lda, ldda, ldb, lddb, info;
    magma_int_t ione = 1;
    magma_int_t ISEED[4] = {0, 0, 0, 1};
    int status = 0;

    magma_opts opts;
    opts.parse_opts( argc, argv );

    printf("%% Inplace transpose requires M == N.\n");
    printf("%%   M     N   CPU GByte/s (ms)    GPU GByte/s (ms)  check   Inplace GB/s (ms)  check\n");
    printf("%%===================================================================================\n");
    for ( int itest = 0; itest < opts.ntest; ++itest ) {
        for ( int iter = 0; iter < opts.niter; ++iter ) {
            M = opts.msize[itest];
            N = opts.nsize[itest];
            lda  = M;
            ldda = magma_roundup( M, opts.align );
            ldb  = N;
            lddb = magma_roundup( N, opts.align );
            gbytes = sizeof(magmaHalf) * 2.0 * M * N / 1e9;

            TESTING_CHECK( magma_smalloc_cpu( &h_A, lda * N ) );
            TESTING_CHECK( magma_smalloc_cpu( &h_B, ldb * M ) );
            TESTING_CHECK( magma_smalloc_cpu( &h_R, ldb * M ) );
            TESTING_CHECK( magma_smalloc( &d_As, ldda * N ) );
            TESTING_CHECK( magma_smalloc( &d_Bs, lddb * M ) );
            TESTING_CHECK( magma_malloc( (void**)&d_A, ldda * N * sizeof(magmaHalf) ) );
            TESTING_CHECK( magma_malloc( (void**)&d_B, lddb * M * sizeof(magmaHalf) ) );

            size = lda * N;
            lapackf77_slarnv( &ione, ISEED, &size, h_A );
            magma_ssetmatrix( M, N, h_A, lda, d_As, ldda, opts.queue );
            magmablas_slag2h( M, N, d_As, ldda, d_A, ldda, &info, opts.queue );
            magmablas_hlag2s( M, N, d_A, ldda, d_As, ldda, opts.queue );
            magma_sgetmatrix( M, N, d_As, ldda, h_A, lda, opts.queue );
            magma_queue_sync( opts.queue );

            // CPU reference transpose
            cpu_time = magma_wtime();
            for ( magma_int_t j = 0; j < N; ++j ) {
                for ( magma_int_t i = 0; i < M; ++i ) {
                    h_B[j + i * ldb] = h_A[i + j * lda];
                }
            }
            cpu_time = magma_wtime() - cpu_time;
            cpu_perf = gbytes / cpu_time;

            // Out-of-place htranspose
            magma_queue_sync( opts.queue );
            gpu_time = magma_wtime();
            magmablas_htranspose( M, N, d_A, ldda, d_B, lddb, opts.queue );
            magma_queue_sync( opts.queue );
            gpu_time = magma_wtime() - gpu_time;
            gpu_perf = gbytes / gpu_time;

            magmablas_hlag2s( N, M, d_B, lddb, d_Bs, lddb, opts.queue );
            magma_sgetmatrix( N, M, d_Bs, lddb, h_R, ldb, opts.queue );
            magma_queue_sync( opts.queue );

            float neg_one = -1.0f;
            size = ldb * M;
            blasf77_saxpy( &size, &neg_one, h_B, &ione, h_R, &ione );
            error = lapackf77_slange( "F", &N, &M, h_R, &ldb, work );

            bool ok = (error == 0.0f);
            status += !ok;

            if ( M == N ) {
                magma_queue_sync( opts.queue );
                gpu_time2 = magma_wtime();
                magmablas_htranspose_inplace( M, d_A, ldda, opts.queue );
                magma_queue_sync( opts.queue );
                gpu_time2 = magma_wtime() - gpu_time2;
                gpu_perf2 = gbytes / gpu_time2;

                magmablas_hlag2s( N, M, d_A, ldda, d_As, ldda, opts.queue );
                magma_sgetmatrix( N, M, d_As, ldda, h_R, ldb, opts.queue );
                magma_queue_sync( opts.queue );

                blasf77_saxpy( &size, &neg_one, h_B, &ione, h_R, &ione );
                error2 = lapackf77_slange( "F", &N, &M, h_R, &ldb, work );
                bool ok2 = (error2 == 0.0f);
                status += !ok2;

                printf("%5lld %5lld   %7.2f (%7.2f)   %7.2f (%7.2f)   %-4s    %7.2f (%7.2f)  %s\n",
                       (long long)M, (long long)N,
                       cpu_perf, cpu_time * 1000.0,
                       gpu_perf, gpu_time * 1000.0, (ok ? "ok" : "fail"),
                       gpu_perf2, gpu_time2 * 1000.0, (ok2 ? "ok" : "fail"));
            }
            else {
                printf("%5lld %5lld   %7.2f (%7.2f)   %7.2f (%7.2f)   %-4s       ---   (  ---  )   ---\n",
                       (long long)M, (long long)N,
                       cpu_perf, cpu_time * 1000.0,
                       gpu_perf, gpu_time * 1000.0, (ok ? "ok" : "fail"));
            }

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

    opts.cleanup();
    TESTING_CHECK( magma_finalize() );
    return status;
}
