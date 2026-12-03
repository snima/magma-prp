#include "magma_internal.h"

// To deal with really large matrices, this launchs multiple super blocks,
// each with up to 64K-1 x 64K-1 thread blocks, which is up to 4194240 x 4194240 matrix with BLK=64.
// CUDA architecture 2.0 limits each grid dimension to 64K-1.
// Instances arose for vectors used by sparse matrices with M > 4194240, though N is small.
const magma_int_t max_blocks = 65535;

// BLK_X and BLK_Y need to be equal for slaset_q to deal with diag & offdiag
// when looping over super blocks.
// Formerly, BLK_X and BLK_Y could be different.
#define BLK_X 64
#define BLK_Y BLK_X



	static __device__
void hlacpy_full_device(
		int m, int n,
		const __half *dA, int ldda,
		__half       *dB, int lddb )
{
	int ind = blockIdx.x*BLK_X + threadIdx.x;
	int iby = blockIdx.y*BLK_Y;
	/* check if full block-column */
	bool full = (iby + BLK_Y <= n);
	/* do only rows inside matrix */
	if ( ind < m ) {
		dA += ind + iby*ldda;
		dB += ind + iby*lddb;
		if ( full ) {
			// full block-column
#pragma unroll
			for( int j=0; j < BLK_Y; ++j ) {
				dB[j*lddb] = dA[j*ldda];
			}
		}
		else {
			// partial block-column
			for( int j=0; j < BLK_Y && iby+j < n; ++j ) {
				dB[j*lddb] = dA[j*ldda];
			}
		}
	}
}


/******************************************************************************/
/*
   Similar to slacpy_full, but updates only the diagonal and below.
   Blocks that are fully above the diagonal exit immediately.

   Code similar to slaset, slacpy, zlat2c, clat2z.
 */
	static __device__
void hlacpy_lower_device(
		int m, int n,
		const __half *dA, int ldda,
		__half       *dB, int lddb )
{
	int ind = blockIdx.x*BLK_X + threadIdx.x;
	int iby = blockIdx.y*BLK_Y;
	/* check if full block-column && (below diag) */
	bool full = (iby + BLK_Y <= n && (ind >= iby + BLK_Y));
	/* do only rows inside matrix, and blocks not above diag */
	if ( ind < m && ind + BLK_X > iby ) {
		dA += ind + iby*ldda;
		dB += ind + iby*lddb;
		if ( full ) {
			// full block-column, off-diagonal block
#pragma unroll
			for( int j=0; j < BLK_Y; ++j ) {
				dB[j*lddb] = dA[j*ldda];
			}
		}
		else {
			// either partial block-column or diagonal block
			for( int j=0; j < BLK_Y && iby+j < n && ind >= iby+j; ++j ) {
				dB[j*lddb] = dA[j*ldda];
			}
		}
	}
}


/******************************************************************************/
/*
   Similar to slacpy_full, but updates only the diagonal and above.
   Blocks that are fully below the diagonal exit immediately.

   Code similar to slaset, slacpy, zlat2c, clat2z.
 */
	static __device__
void hlacpy_upper_device(
		int m, int n,
		const __half *dA, int ldda,
		__half       *dB, int lddb )
{
	int ind = blockIdx.x*BLK_X + threadIdx.x;
	int iby = blockIdx.y*BLK_Y;
	/* check if full block-column && (above diag) */
	bool full = (iby + BLK_Y <= n && (ind + BLK_X <= iby));
	/* do only rows inside matrix, and blocks not below diag */
	if ( ind < m && ind < iby + BLK_Y ) {
		dA += ind + iby*ldda;
		dB += ind + iby*lddb;
		if ( full ) {
			// full block-column, off-diagonal block
#pragma unroll
			for( int j=0; j < BLK_Y; ++j ) {
				dB[j*lddb] = dA[j*ldda];
			}
		}
		else {
			// either partial block-column or diagonal block
			for( int j=0; j < BLK_Y && iby+j < n; ++j ) {
				if ( ind <= iby+j ) {
					dB[j*lddb] = dA[j*ldda];
				}
			}
		}
	}
}


/******************************************************************************/
/*
   kernel wrappers to call the device functions.
 */
	__global__
void hlacpy_full_kernel(
		int m, int n,
		const __half *dA, int ldda,
		__half       *dB, int lddb )
{
	hlacpy_full_device(m, n, dA, ldda, dB, lddb);
}

	__global__
void hlacpy_full_half2_kernel(
		int m2, int n,
		const __half2 *dA2, int ldda2,
		__half2       *dB2, int lddb2 )
{
	int ind = blockIdx.x*BLK_X + threadIdx.x;
	int iby = blockIdx.y*BLK_Y;
	bool full = (iby + BLK_Y <= n);
	if ( ind < m2 ) {
		dA2 += ind + iby*ldda2;
		dB2 += ind + iby*lddb2;
		if ( full ) {
			#pragma unroll
			for( int j=0; j < BLK_Y; ++j ) {
				dB2[j*lddb2] = dA2[j*ldda2];
			}
		}
		else {
			for( int j=0; j < BLK_Y && iby+j < n; ++j ) {
				dB2[j*lddb2] = dA2[j*ldda2];
			}
		}
	}
}

	__global__
void hlacpy_lower_kernel(
		int m, int n,
		const __half *dA, int ldda,
		__half       *dB, int lddb )
{
	hlacpy_lower_device(m, n, dA, ldda, dB, lddb);
}

	__global__
void hlacpy_upper_kernel(
		int m, int n,
		const __half *dA, int ldda,
		__half       *dB, int lddb )
{
	hlacpy_upper_device(m, n, dA, ldda, dB, lddb);
}



	extern "C" void
magmablas_hlacpy(
		magma_uplo_t uplo, magma_int_t m, magma_int_t n,
		magmaHalf_const_ptr dA, magma_int_t ldda,
		magmaHalf_ptr       dB, magma_int_t lddb,
		magma_queue_t queue )
{
#define dA(i_, j_) (dA + (i_) + (j_)*ldda)
#define dB(i_, j_) (dB + (i_) + (j_)*lddb)

	magma_int_t info = 0;
	if ( uplo != MagmaLower && uplo != MagmaUpper && uplo != MagmaFull )
		info = -1;
	else if ( m < 0 )
		info = -2;
	else if ( n < 0 )
		info = -3;
	else if ( ldda < max(1,m))
		info = -5;
	else if ( lddb < max(1,m))
		info = -7;

	if ( info != 0 ) {
		magma_xerbla( __func__, -(info) );
		return;  //info;
	}

	if ( m == 0 || n == 0 ) {
		return;
	}

	assert( BLK_X == BLK_Y );
	const magma_int_t super_NB = max_blocks*BLK_X;
	dim3 super_grid( magma_ceildiv( m, super_NB ), magma_ceildiv( n, super_NB ) );

	dim3 threads( BLK_X, 1 );
	dim3 grid;

	magma_int_t mm, nn;
	if ( uplo == MagmaLower ) {
		for( unsigned int i=0; i < super_grid.x; ++i ) {
			mm = (i == super_grid.x-1 ? m % super_NB : super_NB);
			grid.x = magma_ceildiv( mm, BLK_X );
			for( unsigned int j=0; j < super_grid.y && j <= i; ++j ) {  // from left to diagonal
				nn = (j == super_grid.y-1 ? n % super_NB : super_NB);
				grid.y = magma_ceildiv( nn, BLK_Y );
				if ( i == j ) {  // diagonal super block
					hlacpy_lower_kernel<<< grid, threads, 0, queue->cuda_stream() >>>
						( mm, nn, dA(i*super_NB, j*super_NB), ldda, dB(i*super_NB, j*super_NB), lddb );
				}
				else {           // off diagonal super block
					hlacpy_full_kernel <<< grid, threads, 0, queue->cuda_stream() >>>
						( mm, nn, dA(i*super_NB, j*super_NB), ldda, dB(i*super_NB, j*super_NB), lddb );
				}
			}
		}
	}
	else if ( uplo == MagmaUpper ) {
		for( unsigned int i=0; i < super_grid.x; ++i ) {
			mm = (i == super_grid.x-1 ? m % super_NB : super_NB);
			grid.x = magma_ceildiv( mm, BLK_X );
			for( unsigned int j=i; j < super_grid.y; ++j ) {  // from diagonal to right
				nn = (j == super_grid.y-1 ? n % super_NB : super_NB);
				grid.y = magma_ceildiv( nn, BLK_Y );
				if ( i == j ) {  // diagonal super block
					hlacpy_upper_kernel<<< grid, threads, 0, queue->cuda_stream() >>>
						( mm, nn, dA(i*super_NB, j*super_NB), ldda, dB(i*super_NB, j*super_NB), lddb );
				}
				else {           // off diagonal super block
					hlacpy_full_kernel <<< grid, threads, 0, queue->cuda_stream() >>>
						( mm, nn, dA(i*super_NB, j*super_NB), ldda, dB(i*super_NB, j*super_NB), lddb );
				}
			}
		}
	}
	else {
		if ( (m % 2 == 0) && (ldda % 2 == 0) && (lddb % 2 == 0) &&
		     (((uintptr_t)dA & 3) == 0) && (((uintptr_t)dB & 3) == 0) )
		{
			magma_int_t m2    = m / 2;
			magma_int_t ldda2 = ldda / 2;
			magma_int_t lddb2 = lddb / 2;
			dim3 super_grid2( magma_ceildiv( m2, super_NB ), magma_ceildiv( n, super_NB ) );
			const __half2 *dA2 = reinterpret_cast<const __half2*>(dA);
			__half2       *dB2 = reinterpret_cast<__half2*>(dB);
			for( unsigned int i=0; i < super_grid2.x; ++i ) {
				mm = (i == super_grid2.x-1 ? m2 % super_NB : super_NB);
				grid.x = magma_ceildiv( mm, BLK_X );
				for( unsigned int j=0; j < super_grid2.y; ++j ) {
					nn = (j == super_grid2.y-1 ? n % super_NB : super_NB);
					grid.y = magma_ceildiv( nn, BLK_Y );
					hlacpy_full_half2_kernel<<< grid, threads, 0, queue->cuda_stream() >>>
						( mm, nn, dA2 + i*super_NB + j*super_NB*ldda2, ldda2,
						          dB2 + i*super_NB + j*super_NB*lddb2, lddb2 );
				}
			}
		}
		else {
			for( unsigned int i=0; i < super_grid.x; ++i ) {
				mm = (i == super_grid.x-1 ? m % super_NB : super_NB);
				grid.x = magma_ceildiv( mm, BLK_X );
				for( unsigned int j=0; j < super_grid.y; ++j ) {  // full row
					nn = (j == super_grid.y-1 ? n % super_NB : super_NB);
					grid.y = magma_ceildiv( nn, BLK_Y );
					hlacpy_full_kernel <<< grid, threads, 0, queue->cuda_stream() >>>
						( mm, nn, dA(i*super_NB, j*super_NB), ldda, dB(i*super_NB, j*super_NB), lddb );
				}
			}
		}
	}
}

