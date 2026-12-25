/*
    -- MAGMA (version 2.0) --
       Univ. of Tennessee, Knoxville
       Univ. of California, Berkeley
       Univ. of Colorado, Denver
       @date

       @author Nima Sahraneshinsamani (Universitat Jaume I)
       @author Sandra Catalan (Universitat Jaume I)
       @author Jose R. Herrero (Universitat Politecnica de Catalunya)
*/
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

#include "flops.h"
#include "magma_v2.h"
#include "magma_lapack.h"
#include "testings.h"

int main( int argc, char** argv )
{
    TESTING_CHECK( magma_init() );
    magma_print_environment();

    real_Double_t gflops, gpu_perf, gpu_time, cpu_perf, cpu_time;
    float error, work[1];
    float *h_A, *h_B, *h_X, *h_B_ref;
    magmaFloat_ptr d_As, d_Bs;
    magmaHalf_ptr d_A, d_B, d_dinvA, d_Xbuf;

    magma_int_t M, N, info;
    magma_int_t Ak, lda, ldb, ldda, lddb;
    magma_int_t ISEED[4] = {0, 0, 0, 1};
    const magma_int_t ione = 1;
    int status = 0;

    magma_opts opts;
    opts.parse_opts( argc, argv );

    // FP16 unit roundoff is 2^-11; the solution is accumulated in FP16
    // through several gemm calls, so allow a few FP16 eps (as testing_hgemm).
    float eps = (float)(0.00097656);
    float tol = 5*eps;
    float alpha = 0.29f;

    magma_side_t  sides[2]  = { MagmaLeft, MagmaRight };
    magma_uplo_t  uplos[2]  = { MagmaLower, MagmaUpper };
    magma_trans_t transs[2] = { MagmaNoTrans, MagmaTrans };
    magma_diag_t  diags[2]  = { MagmaNonUnit, MagmaUnit };

    printf("%% Side   Uplo   Trans    Diag     M     N   CPU Gflop/s (sec)   GPU Gflop/s (sec)   ||X_h - X_s||/(||A||*||X_s||)\n");
    printf("%%===============================================================================================================\n");

    for ( int itest = 0; itest < opts.ntest; ++itest ) {
        M = opts.msize[itest];
        N = opts.nsize[itest];

        for ( int is = 0; is < 2; ++is ) {
          for ( int iu = 0; iu < 2; ++iu ) {
            for ( int it = 0; it < 2; ++it ) {
              for ( int id = 0; id < 2; ++id ) {
                magma_side_t  side   = sides[is];
                magma_uplo_t  uplo   = uplos[iu];
                magma_trans_t transA = transs[it];
                magma_diag_t  diag   = diags[id];

                Ak   = (side == MagmaLeft) ? M : N;
                lda  = Ak;
                ldb  = M;
                ldda = magma_roundup( Ak, opts.align );
                lddb = magma_roundup( M,  opts.align );
                gflops = FLOPS_STRSM( side, M, N ) / 1e9;

                TESTING_CHECK( magma_smalloc_cpu( &h_A,     lda * Ak ) );
                TESTING_CHECK( magma_smalloc_cpu( &h_B,     ldb * N  ) );
                TESTING_CHECK( magma_smalloc_cpu( &h_X,     ldb * N  ) );
                TESTING_CHECK( magma_smalloc_cpu( &h_B_ref, ldb * N  ) );
                TESTING_CHECK( magma_smalloc( &d_As, ldda * Ak ) );
                TESTING_CHECK( magma_smalloc( &d_Bs, lddb * N  ) );
                TESTING_CHECK( magma_malloc( (void**)&d_A, ldda * Ak * sizeof(magmaHalf) ) );
                TESTING_CHECK( magma_malloc( (void**)&d_B, lddb * N  * sizeof(magmaHalf) ) );

                magma_int_t dinvA_len = magma_roundup( Ak, 128 ) * 128;
                magma_int_t lddx      = magma_roundup( M, 32 );
                TESTING_CHECK( magma_malloc( (void**)&d_dinvA, dinvA_len * sizeof(magmaHalf) ) );
                TESTING_CHECK( magma_malloc( (void**)&d_Xbuf,  lddx * N  * sizeof(magmaHalf) ) );

                // Well-conditioned diagonally dominant triangular matrix
                magma_int_t nnA = lda * Ak;
                magma_int_t nnB = ldb * N;
                lapackf77_slarnv( &ione, ISEED, &nnA, h_A );
                lapackf77_slarnv( &ione, ISEED, &nnB, h_B );
                for ( magma_int_t j = 0; j < Ak; ++j ) {
                    for ( magma_int_t i = 0; i < Ak; ++i ) {
                        h_A[i + j*lda] *= 0.05f;
                    }
                    h_A[j + j*lda] = (diag == MagmaUnit) ? 1.0f : (2.0f + fabsf(h_A[j + j*lda]));
                }
                memcpy( h_B_ref, h_B, (size_t)ldb * N * sizeof(float) );

                // CPU reference
                cpu_time = magma_wtime();
                blasf77_strsm( lapack_side_const(side), lapack_uplo_const(uplo),
                               lapack_trans_const(transA), lapack_diag_const(diag),
                               &M, &N, &alpha, h_A, &lda, h_B_ref, &ldb );
                cpu_time = magma_wtime() - cpu_time;
                cpu_perf = gflops / cpu_time;

                // Convert A, B to FP16 on GPU
                magma_ssetmatrix( Ak, Ak, h_A, lda, d_As, ldda, opts.queue );
                magma_ssetmatrix( M,  N,  h_B, ldb, d_Bs, lddb, opts.queue );
                magmablas_slag2h( Ak, Ak, d_As, ldda, d_A, ldda, &info, opts.queue );
                magmablas_slag2h( M,  N,  d_Bs, lddb, d_B, lddb, &info, opts.queue );

                // Test magmablas_htrsm_work (version 2) or magmablas_htrsm (version 1, default)
                magma_queue_sync( opts.queue );
                gpu_time = magma_wtime();
                if ( opts.version == 2 ) {
                    magmablas_htrsm_work( side, uplo, transA, diag, M, N, alpha,
                                          d_A, ldda, d_B, lddb,
                                          d_Xbuf, lddx, 1, d_dinvA, dinvA_len, opts.queue );
                }
                else {
                    magmablas_htrsm( side, uplo, transA, diag, M, N, alpha,
                                     d_A, ldda, d_B, lddb, opts.queue );
                }
                magma_queue_sync( opts.queue );
                gpu_time = magma_wtime() - gpu_time;
                gpu_perf = gflops / gpu_time;

                // Convert GPU result back to FP32 and compare with CPU reference
                magmablas_hlag2s( M, N, d_B, lddb, d_Bs, lddb, opts.queue );
                magma_sgetmatrix( M, N, d_Bs, lddb, h_X, ldb, opts.queue );

                float Anorm = lapackf77_slantr( "F", lapack_uplo_const(uplo),
                                                lapack_diag_const(diag), &Ak, &Ak, h_A, &lda, work );
                float Xnorm = lapackf77_slange( "F", &M, &N, h_B_ref, &ldb, work );
                float neg_one = -1.0f;
                blasf77_saxpy( &nnB, &neg_one, h_B_ref, &ione, h_X, &ione );
                error = lapackf77_slange( "F", &M, &N, h_X, &ldb, work ) / (Anorm * Xnorm);

                bool ok = (error < tol);
                status += !ok;
                printf("%-5s  %-5s  %-7s  %-7s  %5lld %5lld   %7.2f (%7.4f)   %7.2f (%7.4f)   %8.2e  %s\n",
                       lapack_side_const(side), lapack_uplo_const(uplo),
                       lapack_trans_const(transA), lapack_diag_const(diag),
                       (long long)M, (long long)N,
                       cpu_perf, cpu_time, gpu_perf, gpu_time,
                       error, (ok ? "ok" : "failed"));

                magma_free_cpu( h_A );
                magma_free_cpu( h_B );
                magma_free_cpu( h_X );
                magma_free_cpu( h_B_ref );
                magma_free( d_As );
                magma_free( d_Bs );
                magma_free( d_A );
                magma_free( d_B );
                magma_free( d_dinvA );
                magma_free( d_Xbuf );
              }
            }
          }
        }
    }

    opts.cleanup();
    TESTING_CHECK( magma_finalize() );
    return status;
}
