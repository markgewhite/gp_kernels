#include <math.h>
#include "kernels.h"

double sq_dist(
    const double *x1, 
    const double *x2, 
    int d)
{
    double sum = 0.0;
    for (int i = 0; i < d; i++) {
        double diff = x1[i] - x2[i];
        sum += diff * diff;
    }
    return sum;
}

void rbf_kernel(
    const double *x, 
    int n, 
    int d, 
    double sigma, 
    double length, 
    double *K)
{
    double coeff = sigma * sigma;
    double denom = 2.0 * length * length;

    for (int i = 0; i < n; i++) {
        for (int j = i; j < n; j++) {
            double dist_sq = sq_dist(&x[i * d], &x[j * d], d);
            K[i * n + j] = coeff * exp(-dist_sq / denom);
            K[j * n + i] = K[i * n + j];  // Symmetric matrix
        }
    }
}

void matern52_kernel(
    const double *x, 
    int n, 
    int d, 
    double sigma, 
    double length, 
    double *K)
{
    double coeff = sigma * sigma;
    double sqrt5 = sqrt(5.0);
    double length_inv = 1.0 / length;

    for (int i = 0; i < n; i++) {
        for (int j = i; j < n; j++) {
            double dist_sq = sq_dist(&x[i * d], &x[j * d], d);
            double dist = sqrt(dist_sq);
            double term1 = sqrt5 * dist * length_inv;
            double term2 = (5.0 * dist_sq) / (3.0 * length * length);
            K[i * n + j] = coeff * (1.0 + term1 + term2) * exp(-term1);
            K[j * n + i] = K[i * n + j];  // Symmetric matrix
        }
    }
}

