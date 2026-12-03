/*
   -- MAGMA (version 2.5.4) --
   Univ. of Tennessee, Knoxville
   Univ. of California, Berkeley
   Univ. of Colorado, Denver
   @date October 2020


   @author Mark Gates
 */
#include "magma_internal.h"

#define NB 64


// each thread block does one NB x n block row of A.
// each thread does one row, starting from left edge and moving right.
	__global__ void
h_max_full(
		int m, int n, float *d_scal,
		half* A, int lda)
{
	half max_diag=0; 
	for (int i=0; i<n;i++){
		if (  __hgt(__habs(A[i+i*lda]), __habs(max_diag))  ){
			max_diag=A[i+i*lda];
		}
	}

	*d_scal=__half2float(max_diag);
}

	__global__ void
h_max_full_dbg(
		int m, int n, float *d_scal,
		half* A, int lda)
{
	//    int ind = blockIdx.x * NB + threadIdx.x;

	printf("GPU side\n");
	for(int i=0; i<m; i++ ){
		for (int j=0; j<n; j++){
			printf("%22.15f\t", __half2float(A[i+j*lda]));

		}
		printf("\n");
	}

	half max_diag=0; 

	for (int i=0; i<n;i++){
		if (  __hgt(__habs(A[i+i*lda]), __habs(max_diag))  ){

			max_diag=A[i+i*lda];

		}
	}

	*d_scal=__half2float(max_diag);

	//	printf("max=%22.15f\n", __half2float(max_diag));
}


	__global__ void
h_dbg(
		int m, int n, float *d_scal,
		half* A, int lda)
{
	//    int ind = blockIdx.x * NB + threadIdx.x;

	printf("GPU side\n");
	for(int i=0; i<m; i++ ){
		for (int j=0; j<n; j++){
			printf("%22.15f\t", __half2float(A[i+j*lda]));

		}
		printf("\n");
	}

	//	half max_diag=0; 

	//	for (int i=0; i<n;i++){
	//		if (  __hgt(__habs(A[i+i*lda]), __habs(max_diag))  ){
	//
	//			max_diag=A[i+i*lda];
	//
	//		}
	//	}

	//	*d_scal=__half2float(max_diag);

	//	printf("max=%22.15f\n", __half2float(max_diag));
}


/*
   __global__ void
   h_max_full_scal(
   int m, int n, float mul,
   half* A, half*TU, int row, int col ,int lda)
   {
//    int ind = blockIdx.x * NB + threadIdx.x;

printf("GPU side\n");
for(int i=0; i<m; i++ ){
for (int j=0; j<n; j++){
printf("%22.15f\t", __half2float(A[i+j*lda]));

}
printf("\n");
}

half max_diag=0; 

for (int i=0; i<n;i++){
if (  __hgt(__habs(A[i+i*lda]), __habs(max_diag))  ){

max_diag=A[i+i*lda];

}
}

printf("max=%22.15f\n", __half2float(max_diag));
}
 */

	__global__ void
hlascl_down_full(
		int m, int n, double scal_fac,
		half* A, int lda)
{
	half mul=__float2half((float)scal_fac); 
	int ind = blockIdx.x * NB + threadIdx.x;

	A += ind;
	if (ind < m) {
		for (int j=0; j < n; j++ )
			//            A[j*lda] *= mul;
			A[j*lda] = __hmul(A[j*lda], mul);
	}
}



/***************************************************************************//**
									       Purpose
									       -------
									       SLASCL multiplies the M by N real matrix A by the real scalar
									       CTO/CFROM.  This is done without over/underflow as long as the final
									       result CTO*A(I,J)/CFROM does not over/underflow. TYPE specifies that
									       A may be full, upper triangular, lower triangular.

									       Arguments
									       ---------
									       @param[in]
									       type    magma_type_t
									       TYPE indices the storage type of the input matrix A.
									       = MagmaFull:   full matrix.
									       = MagmaLower:  lower triangular matrix.
									       = MagmaUpper:  upper triangular matrix.
									       Other formats that LAPACK supports, MAGMA does not currently support.

									       @param[in]
									       kl      INTEGER
									       Unused, for LAPACK compatability.

									       @param[in]
									       ku      KU is INTEGER
									       Unused, for LAPACK compatability.

									       @param[in]
									       cfrom   REAL

									       @param[in]
									       cto     REAL
									       \n
									       The matrix A is multiplied by CTO/CFROM. A(I,J) is computed
									       without over/underflow if the final result CTO*A(I,J)/CFROM
									       can be represented without over/underflow.
									       CFROM must be nonzero. CFROM and CTO must not be NAN.

									       @param[in]
									       m       INTEGER
									       The number of rows of the matrix A.  M >= 0.

									       @param[in]
									       n       INTEGER
									       The number of columns of the matrix A.  N >= 0.

									       @param[in,out]
									       dA      REAL array, dimension (LDDA,N)
									       The matrix to be multiplied by CTO/CFROM.  See TYPE for the
									       storage type.

									       @param[in]
									       ldda    INTEGER
									       The leading dimension of the array A.  LDDA >= max(1,M).

									       @param[out]
									       info    INTEGER
									       -     = 0:  successful exit
									       -     < 0:  if INFO = -i, the i-th argument had an illegal value.

									       @param[in]
									       queue   magma_queue_t
									       Queue to execute in.

									       @ingroup magma_lascl
									      *******************************************************************************/
	extern "C" void
magmablas_hmax_full(
		magma_type_t type, magma_int_t kl, magma_int_t ku,
		float cfrom, float cto,
		magma_int_t m, magma_int_t n,
		magmaHalf_ptr dA, magma_int_t ldda, magmaHalf_ptr TU, magma_int_t row, magma_int_t col, double max_apply_scal, double scale_fact, float *scal_v, float *max_panel,
		magma_queue_t queue,
		magma_int_t *info )
{
	/*   *info = 0;
	     if ( type != MagmaLower && type != MagmaUpper && type != MagmaFull )
	 *info = -1;
	 else if ( cfrom == 0 || isnan(cfrom) )
	 *info = -4;
	 else if ( isnan(cto) )
	 *info = -5;
	 else if ( m < 0 )
	 *info = -6;
	 else if ( n < 0 )
	 *info = -3;
	 else if ( ldda < max(1,m) )
	 *info = -7;

	 if (*info != 0) {
	 magma_xerbla( __func__, -(*info) );
	 return;  //info;
	 }
	 */

	//  dim3 threads( NB );
	//  dim3 grid( magma_ceildiv( m, NB ) );

	//   float smlnum, bignum, cfromc, ctoc, cto1, cfrom1, mul;
	//   magma_int_t done = false;

	// Uses over/underflow procedure from LAPACK slascl
	// Get machine parameters
	//    smlnum = lapackf77_slamch("s");
	//    bignum = 1 / smlnum;

	//    cfromc = cfrom;
	//    ctoc   = cto;
	//    int cnt = 0;


	float h_scal = 0.0f;
	float *d_scal = NULL;
	if (MAGMA_SUCCESS != magma_smalloc(&d_scal, 1)) {
		*info = MAGMA_ERR_DEVICE_ALLOC;
		return;
	}

	h_max_full<<< 1, 1, 0, queue->cuda_stream() >>>(m, n, d_scal, dA, ldda);
	magma_sgetvector(1, d_scal, 1, &h_scal, 1, queue);
	magma_free(d_scal);
	*max_panel = h_scal;

	int pow_flag = 1;
	int i_pow = 0;
	while (pow_flag > 0 && i_pow < 10) {
		if (fabs(h_scal * pow(2, -i_pow)) < pow(2, -2)) {
			pow_flag = 0;
		}
		i_pow++;
	}

	if (pow_flag == 0) {
		*scal_v = i_pow;
	}
	else {
		*scal_v = 0;
	}
}
