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

    real_Double_t gflops, magma_perf, magma_time;
    float error, work[1];
    float *h_A, *h_dinvA, *h_ref;
    magmaFloat_ptr d_As, d_dinvAs;
    magmaHalf_ptr d_A, d_dinvA;
    magma_int_t N, lda, ldda, nb = 128, nblock, size_inv, info;
    magma_int_t ione = 1;
    magma_int_t ISEED[4] = {0, 0, 0, 1};
    int status = 0;

    magma_opts opts;
    opts.parse_opts( argc, argv );
    // inverting a block in FP16 loses about log2(nb) digits more than a
    // single product, so allow about 10 FP16 eps (see testing_hgemm)
    float eps = (float)(0.00097656);
    float tol = 10*eps;

    magma_uplo_t uplos[] = { MagmaLower, MagmaUpper };
    magma_diag_t diags[] = { MagmaNonUnit, MagmaUnit };

    printf("%% Uplo   Diag        N   GPU Gflop/s (ms)   ||A_blk*inv(A_blk)-I||/(nb*||A||)\n");
    printf("%%===========================================================================\n");
    for ( int itest = 0; itest < opts.ntest; ++itest ) {
      N = opts.nsize[itest];
      lda = N;
      ldda = magma_roundup( lda, opts.align );
      nblock = magma_ceildiv( N, nb );
      size_inv = nblock * nb * nb;
      gflops = nblock * FLOPS_STRTRI( nb ) / 1e9;

      for ( int iu = 0; iu < 2; ++iu ) {
        for ( int id = 0; id < 2; ++id ) {
          magma_uplo_t uplo = uplos[iu];
          magma_diag_t diag = diags[id];

          TESTING_CHECK( magma_smalloc_cpu( &h_A,     lda * N ) );
          TESTING_CHECK( magma_smalloc_cpu( &h_dinvA, size_inv ) );
          TESTING_CHECK( magma_smalloc_cpu( &h_ref,   nb * nb ) );
          TESTING_CHECK( magma_smalloc( &d_As,     ldda * N ) );
          TESTING_CHECK( magma_smalloc( &d_dinvAs, size_inv ) );
          TESTING_CHECK( magma_malloc( (void**)&d_A,     ldda * N * sizeof(magmaHalf) ) );
          TESTING_CHECK( magma_malloc( (void**)&d_dinvA, size_inv * sizeof(magmaHalf) ) );

          magma_int_t nn = lda * N;
          lapackf77_slarnv( &ione, ISEED, &nn, h_A );
          for ( magma_int_t j = 0; j < N; ++j ) {
              for ( magma_int_t i = 0; i < N; ++i ) {
                  h_A[i + j * lda] *= 0.05f;
              }
              h_A[j + j * lda] = (diag == MagmaUnit) ? 1.0f : (2.0f + fabsf(h_A[j + j * lda]));
          }

          magma_ssetmatrix( N, N, h_A, lda, d_As, ldda, opts.queue );
          magmablas_slag2h( N, N, d_As, ldda, d_A, ldda, &info, opts.queue );
          magma_queue_sync( opts.queue );

          magma_time = magma_wtime();
          magmablas_htrtri_diag( uplo, diag, N, d_A, ldda, d_dinvA, opts.queue );
          magma_queue_sync( opts.queue );
          magma_time = magma_wtime() - magma_time;
          magma_perf = gflops / magma_time;

          magmablas_hlag2s( nb, nblock * nb, d_dinvA, nb, d_dinvAs, nb, opts.queue );
          magma_sgetmatrix( nb, nblock * nb, d_dinvAs, nb, h_dinvA, nb, opts.queue );
          magma_queue_sync( opts.queue );

          // Check each diagonal block: B = inv(A_blk), verify A_blk * B == I
          error = 0.0f;
          for ( magma_int_t k = 0; k < N; k += nb ) {
              magma_int_t jb = min( nb, N - k );
              // Copy A_blk into h_ref (triangular)
              memset( h_ref, 0, (size_t)nb * nb * sizeof(float) );
              for ( magma_int_t j = 0; j < jb; ++j ) {
                  for ( magma_int_t i = 0; i < jb; ++i ) {
                      if ( (uplo == MagmaLower && i >= j) || (uplo == MagmaUpper && i <= j) ) {
                          h_ref[i + j * nb] = (i == j && diag == MagmaUnit) ? 1.0f : h_A[(k + i) + (k + j) * lda];
                      }
                  }
              }
              float Anorm = lapackf77_slange( "F", &jb, &jb, h_ref, &nb, work );
              float *inv_blk = h_dinvA + (k / nb) * nb * nb;
              // Compare against CPU lapackf77_strtri reference
              for ( magma_int_t j = 0; j < jb; ++j ) {
                  for ( magma_int_t i = 0; i < jb; ++i ) {
                      if ( (uplo == MagmaLower && i >= j) || (uplo == MagmaUpper && i <= j) ) {
                          h_ref[i + j * nb] = h_A[(k + i) + (k + j) * lda];
                      } else {
                          h_ref[i + j * nb] = 0.0f;
                      }
                  }
              }
              lapackf77_strtri( lapack_uplo_const(uplo), lapack_diag_const(diag), &jb, h_ref, &nb, &info );
              for ( magma_int_t j = 0; j < jb; ++j ) {
                  for ( magma_int_t i = 0; i < jb; ++i ) {
                      if ( (uplo == MagmaLower && i >= j) || (uplo == MagmaUpper && i <= j) ) {
                          h_ref[i + j * nb] -= inv_blk[i + j * nb];
                      } else {
                          h_ref[i + j * nb] = 0.0f;
                      }
                  }
              }
              float blk_err = lapackf77_slange( "F", &jb, &jb, h_ref, &nb, work ) / (jb * Anorm);
              if (!std::isfinite(blk_err)) error = INFINITY;
              else if (blk_err > error) error = blk_err;
          }

          bool ok = (error < tol);
          status += !ok;
          printf("%-6s %-9s %5lld   %7.2f (%7.3f)   %8.2e  %s\n",
                 lapack_uplo_const(uplo), lapack_diag_const(diag), (long long)N,
                 magma_perf, magma_time * 1000.0, error, (ok ? "ok" : "failed"));

          magma_free_cpu( h_A );
          magma_free_cpu( h_dinvA );
          magma_free_cpu( h_ref );
          magma_free( d_As );
          magma_free( d_dinvAs );
          magma_free( d_A );
          magma_free( d_dinvA );
          fflush( stdout );
        }
      }
      printf("\n");
    }

    opts.cleanup();
    TESTING_CHECK( magma_finalize() );
    return status;
}
