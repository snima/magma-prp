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

       Tester for magmablas_htranspose, derived from testing_ztranspose.cpp.
*/
// includes, system
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

// includes, project
#include "magma_v2.h"
#include "magma_lapack.h"
#include "testings.h"


/* ////////////////////////////////////////////////////////////////////////////
   -- Testing htranspose
   The FP16 input is made from FP32 random numbers, so the transpose
   must be exact.
*/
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
    magma_int_t ISEED[4] = {0,0,0,1};
    float c_neg_one = MAGMA_S_NEG_ONE;
    int status = 0;

    magma_opts opts;
    opts.parse_opts( argc, argv );

    printf("%%   M     N   CPU GByte/s (ms)    GPU GByte/s (ms)   check\n");
    printf("%%==========================================================\n");
    for( int itest = 0; itest < opts.ntest; ++itest ) {
        for( int iter = 0; iter < opts.niter; ++iter ) {
            M = opts.msize[itest];
            N = opts.nsize[itest];
            lda  = M;
            ldda = magma_roundup( M, opts.align );  // multiple of 32 by default
            ldb  = N;
            lddb = magma_roundup( N, opts.align );  // multiple of 32 by default
            // load entire matrix, save entire matrix
            gbytes = sizeof(magmaHalf) * 2.*M*N / 1e9;

            TESTING_CHECK( magma_smalloc_cpu( &h_A, lda*N ));
            TESTING_CHECK( magma_smalloc_cpu( &h_B, ldb*M ));
            TESTING_CHECK( magma_smalloc_cpu( &h_R, ldb*M ));
            TESTING_CHECK( magma_smalloc( &d_As, ldda*N ));
            TESTING_CHECK( magma_smalloc( &d_Bs, lddb*M ));
            TESTING_CHECK( magma_malloc( (void**) &d_A, ldda*N*sizeof(magmaHalf) ));
            TESTING_CHECK( magma_malloc( (void**) &d_B, lddb*M*sizeof(magmaHalf) ));

            // A is rounded to FP16 and back, so the reference is exact
            size = lda*N;
            lapackf77_slarnv( &ione, ISEED, &size, h_A );
            magma_ssetmatrix( M, N, h_A, lda, d_As, ldda, opts.queue );
            magmablas_slag2h( M, N, d_As, ldda, d_A, ldda, &info, opts.queue );
            magmablas_hlag2s( M, N, d_A, ldda, d_As, ldda, opts.queue );
            magma_sgetmatrix( M, N, d_As, ldda, h_A, lda, opts.queue );

            /* =====================================================================
               Performs operation using naive transpose on CPU
               =================================================================== */
            cpu_time = magma_wtime();
            for( magma_int_t j = 0; j < N; ++j ) {
                for( magma_int_t i = 0; i < M; ++i ) {
                    h_B[j + i*ldb] = h_A[i + j*lda];
                }
            }
            cpu_time = magma_wtime() - cpu_time;
            cpu_perf = gbytes / cpu_time;

            /* ====================================================================
               Performs operation using MAGMA, out-of-place
               =================================================================== */
            gpu_time = magma_sync_wtime( opts.queue );
            magmablas_htranspose( M, N, d_A, ldda, d_B, lddb, opts.queue );
            gpu_time = magma_sync_wtime( opts.queue ) - gpu_time;
            gpu_perf = gbytes / gpu_time;

            /* =====================================================================
               Check the result
               =================================================================== */
            magmablas_hlag2s( N, M, d_B, lddb, d_Bs, lddb, opts.queue );
            magma_sgetmatrix( N, M, d_Bs, lddb, h_R, ldb, opts.queue );

            size = ldb*M;
            blasf77_saxpy( &size, &c_neg_one, h_B, &ione, h_R, &ione );
            error = lapackf77_slange( "F", &N, &M, h_R, &ldb, work );

            printf("%5lld %5lld   %7.2f (%7.2f)   %7.2f (%7.2f)   %s\n",
                   (long long) M, (long long) N,
                   cpu_perf, cpu_time*1000., gpu_perf, gpu_time*1000.,
                   (error == 0. ? "ok" : "failed") );
            status += ! (error == 0.);

            magma_free_cpu( h_A );
            magma_free_cpu( h_B );
            magma_free_cpu( h_R );
            magma_free( d_As );
            magma_free( d_Bs );
            magma_free( d_A );
            magma_free( d_B );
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
