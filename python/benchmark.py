"""
Benchmark performance of C kernel against pure Python implementations
This should demonstrate the performance benefits of using C 
for computationally intensive tasks.
"""

import time
import numpy as np
from gp_kernels import rbf_kernel, matern52_kernel
from sklearn.gaussian_process.kernels import RBF, Matern

def benchmark_kernel(kernel_name: str, 
                     n_points: int,
                     n_dims: int,
                     sigma: float, 
                     length_scale: float, 
                     n_runs: int = 10) -> None:
    
    x = np.random.rand(n_points, n_dims)  # n_points samples, 5 features

    if kernel_name == "rbf":
        # Benchmark C implementation
        _ = rbf_kernel(x, sigma, length_scale) # warm up
        start_c = time.time()
        for _ in range(n_runs):
            K_c = rbf_kernel(x, sigma, length_scale)
        end_c = time.time()
        c_time = end_c - start_c

        # Benchmark Python implementation
        kernel_py = RBF(length_scale=length_scale)
        _ = kernel_py(x)  # warm up
        start_py = time.time()
        for _ in range(n_runs):
            K_py = kernel_py(x)
        end_py = time.time()
        py_time = end_py - start_py

    elif kernel_name == "matern":
        # Benchmark C implementation
        _ = matern52_kernel(x, sigma, length_scale)  # warm up
        start_c = time.time()
        for _ in range(n_runs):
            K_c = matern52_kernel(x, sigma, length_scale)
        end_c = time.time()
        c_time = end_c - start_c

        # Benchmark Python implementation
        kernel_py = Matern(length_scale=length_scale, nu=2.5)
        _ = kernel_py(x)  # warm up
        start_py = time.time()
        for _ in range(n_runs):
            K_py = kernel_py(x)
        end_py = time.time()
        py_time = end_py - start_py

    else:
        raise ValueError("Unknown kernel name")

    # Verify correctness
    # Compare based on absolute difference
    max_diff = np.max(np.abs(K_c - K_py))
    if max_diff > 1e-8:
        raise ValueError(f"Kernels ({kernel_name}) do not match! Max difference: {max_diff}")
            
    return {
        'n_points': n_points,
        'n_dims': n_dims,
        'c_time_ms': c_time * 1000 / n_runs,
        'py_time_ms': py_time * 1000 / n_runs,
        'speedup': py_time / c_time
    }

def main():
    print("GP Kernel Benchmarks: C vs Python sklearn")
    print("-----------------------------------------")

    test_cases = [
        ("rbf", 100, 5, 1.0, 1.0),
        ("rbf", 500, 5, 1.0, 1.0),
        ("rbf", 1000, 5, 1.0, 1.0),
        ("matern", 100, 5, 1.0, 1.0),
        ("matern", 500, 5, 1.0, 1.0),
        ("matern", 1000, 5, 1.0, 1.0)
    ]

    print(f"{'Kernel':<10} {'Points':<10} {'Dims':<10} {'C Time (ms)':<15} {'Python Time (ms)':<20} {'Speedup':<10}")
    for kernel_name, n_points, n_dims, sigma, length_scale in test_cases:
        result = benchmark_kernel(kernel_name, n_points, n_dims, sigma, length_scale)
        print(f"{kernel_name:<10} {n_points:<10} {n_dims:<10} {result['c_time_ms']:<15.3f} {result['py_time_ms']:<20.3f} {result['speedup']:<10.2f}")
    print()

if __name__ == "__main__":
    main()
