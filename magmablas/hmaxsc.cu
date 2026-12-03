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
hlmaxsc(
    int m, int n, float *max_diag,
    half* A, int lda)
{
#define  A(i_, j_) (A  + (i_)       + (j_)*lda)
	half max=0; 
	for (int i=0; i<m; i++){
			if (__hgt(__habs(A[i+i*lda]), __habs(max))){
				max=A[i+i*lda];
				printf("%22.15f\n", __half2float(max));
			}
	}

	max_diag[0]=__half2float(max); 

#undef A
}




//******************************************************************************
extern "C" void
magmablas_hmaxsc(
    magma_type_t type, magma_int_t kl, magma_int_t ku,
    float cfrom, float *max_diag,
    magma_int_t m, magma_int_t n,
    magmaHalf_ptr dA, magma_int_t ldda,
    magma_queue_t queue,
    magma_int_t *info )
{
    *info = 0;

hlmaxsc  <<< 1, 1, 0, queue->cuda_stream() >>> (m, n, max_diag, dA, ldda);    

printf("max detected=%22.15f\n", max_diag[0]);

}
