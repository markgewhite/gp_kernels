#ifndef KERNELS_H
#define KERNELS_H

// Squared Exponential Kernel
void rbf_exponential_kernel(
    const double *x,    // n x d input matrix (row-major) 
    int n,              // number of data points
    int d,              // number of dimensions
    double sigma,       // signal variance parameter
    double length,      // length-scale parameter
    double *K           // n x n output kernel matrix (pre-allocated)
);

// Matern 5/2 Kernel
void matern52_kernel(
    const double *x,    // n x d input matrix (row-major) 
    int n,              // number of data points
    int d,              // number of dimensions
    double sigma,       // signal variance parameter
    double length,      // length-scale parameter
    double *K           // n x n output kernel matrix (pre-allocated)
);

// Euclidean squared distance between two points
double sq_dist(
    const double *x1,    // n x d input matrix (row-major) 
    const double *x2,    // n x d input matrix (row-major) 
    int d                // number of dimensions
);

#endif // KERNELS_H