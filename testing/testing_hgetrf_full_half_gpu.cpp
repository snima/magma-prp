/*
   -- MAGMA (version 2.5.4) --
   Univ. of Tennessee, Knoxville
   Univ. of California, Berkeley
   Univ. of Colorado, Denver
   @date October 2020

   @author Mark Gates
   @author Nima Sahraneshinsamani
   @note   Developed under the supervision and with conceptual contributions
           from Prof. José R. Herrero.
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


void read_f ( float *A, char * fname, magma_int_t ln){

	FILE* file;
	file = fopen(fname, "r");
	 if (file == NULL)
		 exit(EXIT_FAILURE);

 	 char *line;
	size_t len = 0;
	int i=0;
			   
	while ((getline(&line, &len, file)) != -1)
       	{
		if (i<ln)
		A[i] = atof(line);
		i++;
	}
}

void read_d ( double *A, char * fname, magma_int_t ln){

	FILE* file;
	file = fopen(fname, "r");
	 if (file == NULL)
		 exit(EXIT_FAILURE);

 	 char *line;
	size_t len = 0;
	int i=0;
			   
	while ((getline(&line, &len, file)) != -1)
       	{
		if (i<ln)
		A[i] = atof(line);
		i++;
	}
}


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

//	for (int i=0; i< m*n; i++)
//		A[i]=A[i]/4000; 
	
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
		magma_int_t *ipiv, double *A_copy )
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

//	for (int is=0; is<n; is++)
//		b[is]/=2000; 


	blasf77_dcopy( &n, b, &ione, x, &ione );

//	printf("\nb=[\n");
///	for (int i=0; i<n; i++)
//		printf("\t%22.15f\n", b[i]);
//
//	printf("];\n");
//
	// solve Ax = b
	lapackf77_dgetrs( "Notrans", &n, &ione, A, &lda, ipiv, x, &n, &info );
	if (info != 0) {
		printf("lapackf77_dgetrs returned error %lld: %s.\n",
				(long long) info, magma_strerror( info ));
	}

//	printf("\nx=[\n");
//	for (int i=0; i<n; i++)
//		printf("\t%22.15f\n", x[i]);
//
//	printf("];\n");


	// reset to original A
	init_matrix( opts, m, n, A, lda );

	for (int i=0; i<n*lda; i++)
		A[i]=A_copy[i];

//	printf("\n\n\nA\n\n");
//	for (int i=0; i<m; i++){
//		for (int j=0; j<n; j++){
//			printf("%22.5f\t",A[i+j+lda]);
//		}
//	printf("\n");
//}
	// compute r = Ax - b, saved in b
	blasf77_dgemv( "Notrans", &m, &n, &c_one, A, &lda, x, &ione, &c_neg_one, b, &ione );

	// compute residual |Ax - b| / (n*|A|*|x|)
	double norm_x, norm_A, norm_r, work[1];
	norm_A = lapackf77_dlange( "F", &m, &n, A, &lda, work );
	norm_r = lapackf77_dlange( "F", &n, &ione, b, &n, work );
	norm_x = lapackf77_dlange( "F", &n, &ione, x, &n, work );

//	printf( "r=\n" ); magma_dprint( 1, n, b, 1 );

	magma_free_cpu( x );
	magma_free_cpu( b );

	printf( "\n r=%.2e, A=%.2e, x=%.2e, n=%lld\n", norm_r, norm_A, norm_x, (long long) n );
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
		magma_int_t *ipiv, double *h_A_copy)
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
	for (i = 0; i < N*lda; i++)
		A[i]=h_A_copy[i];

//	printf("A_copy\n");
//	magma_dprint (M, N, A, lda);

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

	double norm_m_A, norm_m_L, norm_m_U;


	norm_m_A=lapackf77_dlange("M", &M, &N, A, &lda, work);
	norm_m_L = lapackf77_dlange("M", &M, &min_mn, L, &M, work);
	norm_m_U = lapackf77_dlange("M", &min_mn, &N, U, &min_mn, work);

	printf("Norm M A =%8.2e \n", norm_m_A);
	printf("Norm M L=%8.2e \n", norm_m_L);
	printf("Norm M U=%8.2e \n", norm_m_U);
	printf("Growth Factor =%8.2e \n", norm_m_U/norm_m_A);

	magma_free_cpu( A );
	magma_free_cpu( L );
	magma_free_cpu( U );

	printf("M=%d\tN=%d\tresidual_no_normal PA-LU =%8.2e \t",M, N, residual);

	return residual / (matnorm * N);
}


/* ////////////////////////////////////////////////////////////////////////////
   -- Testing dgetrf
   */
int main( int argc, char** argv)
{
	TESTING_CHECK( magma_init() );
	magma_print_environment();

	real_Double_t   gflops, gpu_perf, gpu_time, cpu_perf=0, cpu_time=0;
	double          error;
	double *h_A;
	double *h_A_copy_const;



	magmaDouble_ptr d_A;
	magma_int_t     *ipiv;
	magma_int_t M, N, n2, lda, ldda, info, min_mn;
	int status = 0;

	magma_opts opts;
	opts.parse_opts( argc, argv );

	double tol = opts.tolerance * lapackf77_dlamch("E");

	printf("%% version %lld\n", (long long) opts.version );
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
//			printf("ldda=%d\naligne=%d\n", ldda, opts.align); 
			gflops = FLOPS_DGETRF( M, N ) / 1e9;

			TESTING_CHECK( magma_imalloc_cpu( &ipiv, min_mn ));
			TESTING_CHECK( magma_dmalloc_cpu( &h_A,  n2     ));
			TESTING_CHECK( magma_dmalloc_cpu( &h_A_copy_const,  n2     ));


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
//Create a GMP Matrix in h_A_GMP;
//
	double *h_A_GMP;
	TESTING_CHECK( magma_dmalloc_cpu( &h_A_GMP,  n2     ));
	double *h_L_GMP;
	TESTING_CHECK( magma_dmalloc_cpu( &h_L_GMP,  n2     ));
	double *h_U_GMP;
	TESTING_CHECK( magma_dmalloc_cpu( &h_U_GMP,  n2     ));
	double *h_T_GMP;
	TESTING_CHECK( magma_dmalloc_cpu( &h_T_GMP,  n2     ));


	double c_GMP=0.8; 
	double d_GMP=1+c_GMP; 


	for (magma_int_t il= 0; il<M; il++ ){
		for (magma_int_t jl= 0; jl<N; jl++ ){
			h_L_GMP[il+lda*jl]=0.00; 
		}
	}

	for (magma_int_t il= 0; il<M; il++ ){
		for (magma_int_t jl= 0; jl<N; jl++ ){
			h_U_GMP[il+lda*jl]=0.00; 
		}
	}

	for (magma_int_t il= 0; il<M; il++ ){
		for (magma_int_t jl= 0; jl<N; jl++ ){
			h_T_GMP[il+lda*jl]=0.00; 
		}
	}

	for (magma_int_t il= 0; il<M; il++ ){
		for (magma_int_t jl= 0; jl<N; jl++ ){
			h_A_GMP[il+lda*jl]=0.00; 
		}
	}


	for (magma_int_t il= 0; il<min_mn; il++ )
		h_L_GMP[il+lda*il]=1; 

	for (magma_int_t jl= 0; jl<N; jl++ ){
		for (magma_int_t il= jl+1; il<N; il++ ){
			h_L_GMP[il+lda*jl]=-c_GMP; 
		}
	}

init_matrix( opts, M, N, h_U_GMP, lda );

	for (magma_int_t jl= 0; jl<N; jl++ ){
		for (magma_int_t il= jl+1; il<N; il++ ){
			h_U_GMP[il+lda*jl]=0; 
		}
	}

	for (magma_int_t il= 0; il<N; il++ ){
			h_U_GMP[il+lda*(N-1)]=pow(d_GMP, il ); 
	}

        double alpha = MAGMA_D_ONE;
	double beta  = MAGMA_D_ZERO;

	blasf77_dgemm("N", "N", &M, &N, &min_mn,
			&alpha, h_L_GMP, &M, h_U_GMP, &min_mn, &beta, h_A_GMP, &lda);


	double work[1]; 
	double norm_max_A=lapackf77_dlange("M", &M, &N, h_A_GMP, &lda, work);
	double norm_inf_A=0;//lapackf77_dlange("I", &M, &N, h_A_GMP, &lda, work);

	for (int in=0; in<M; in++){
		if ( fabs(h_A_GMP[in+lda*(M-1)]) > fabs(norm_inf_A) ){
			norm_inf_A=h_A_GMP[in+lda*(M-1)];
		}
	}


	double theta=norm_max_A/norm_inf_A; 

	        for (magma_int_t il= 0; il<N; il++ ){
			 h_A_GMP[il+lda*(M-1)]*=theta;
	        }




//magma_dprint(M, N, h_L_GMP, lda);
//magma_dprint(M, N, h_U_GMP, lda);
//magma_dprint(M, N, h_A_GMP, lda);

		init_matrix( opts, M, N, h_A, lda );
		memcpy( h_A_copy_const, h_A, (size_t)n2 * sizeof(double) );

		double norm_m_A = lapackf77_dlange("M", &M, &N, h_A_copy_const, &lda, work);
		MAGMA_UNUSED(norm_m_A);

		if ( opts.version == 3 ) {
			// no pivoting versions, so set ipiv to identity
			for (magma_int_t i=0; i < min_mn; ++i ) {
				ipiv[i] = i+1;
			}
		}
		magma_dsetmatrix( M, N, h_A, lda, d_A, ldda, opts.queue );

		gpu_time = magma_wtime();
		if ( opts.version == 1 ) {
			magma_dhgetrf_native( M, N, d_A, ldda, ipiv, &info);
		}
		else if ( opts.version == 2 ) {
			magma_dgetrf_gpu( M, N, d_A, ldda, ipiv, &info);
		}
		else if ( opts.version == 3 ) {
			magma_dgetrf_nopiv_gpu( M, N, d_A, ldda, &info);
		}
			gpu_time = magma_wtime() - gpu_time;
			gpu_perf = gflops / gpu_time;
			if (info != 0) {
				printf("magma_dgetrf_gpu returned error %lld: %s.\n",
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
				printf("%5lld %5lld     ---   (  ---  )   %7.2f (%7.7f)",
						(long long) M, (long long) N, gpu_perf, gpu_time );
			}
			if ( opts.check == 2 ) {
				magma_dgetmatrix( M, N, d_A, ldda, h_A, lda, opts.queue );
				error = get_residual( opts, M, N, h_A, lda, ipiv, h_A_copy_const );
				printf("   %8.2e   %s\n", error, (error < tol ? "ok" : "failed"));
				status += ! (error < tol);
			}
			else if ( opts.check ) {

				double *h_A_copy;
				TESTING_CHECK( magma_dmalloc_cpu( &h_A_copy,  n2     ));
				magma_dgetmatrix( M, N, d_A, ldda, h_A_copy, lda, opts.queue );

        magma_queue_sync( opts.queue );
	        
//		                       printf("Final\n");
//		magma_dprint_gpu (M, N, d_A, ldda, opts.queue);


				if (M == N) {
					error = get_residual( opts, M, N, h_A_copy, lda, ipiv, h_A_copy_const );
					printf(" residual error normal\t  %8.2e   %s\n", error, (error < tol ? "ok" : "Ok"));
					status += ! (error < tol);
				}
				magma_free_cpu(h_A_copy);

				magma_dgetmatrix( M, N, d_A, ldda, h_A, lda, opts.queue );
				error = get_LU_error( opts, M, N, h_A, lda, ipiv, h_A_copy_const);
				printf("   %8.2e   %s\n", error, (error < tol ? "ok" : "Ok"));
				status += ! (error < tol);
			}
			else {
				printf("     ---  \n");
			}

//			FILE *fpt; 
//			fpt = fopen("lmix_32_piv.csv", "w+");
//
//			for (int ip=0; ip<M; ip++ ){
//				fprintf(fpt,"%d, %d\n", ip+1, ipiv[ip] );
//			}
//
//			fclose(fpt);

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
