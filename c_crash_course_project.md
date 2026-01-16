# C Crash Course: Surrogate Model Kernel Computation

## Strategic Purpose

This mini-project serves three objectives for your SoftInWay application:

1. **Legitimate C experience** you can honestly discuss in interview
2. **Direct relevance** to their surrogate modelling and computational efficiency requirements
3. **Demonstrates Python-C interoperability**—a real-world MLOps pattern for performance-critical code

---

## Project Overview

### What You'll Build

A C library implementing Gaussian Process (GP) kernel computations with a Python interface via ctypes. This directly connects to your PhD surrogate model work while demonstrating:

- C programming competency
- Understanding of when/why to use C for performance
- Python-C integration (how production ML systems often work)
- Numerical computing fundamentals

### Why This Project?

SoftInWay's job description explicitly mentions:

> "Create data reduction models to reduce computational resources"
> "Optimize machine learning models to ensure real-time performance"

GP kernel matrix computation is O(n²) and often the bottleneck in surrogate model training. Showing you can drop to C for this hot path is precisely what they need.

---

## Project Scope

### Core Deliverables

```
gp_kernels_c/
├── src/
│   ├── kernels.c          # Kernel implementations
│   ├── kernels.h          # Header file with function declarations
│   └── matrix_ops.c       # Matrix utilities (optional)
├── python/
│   ├── gp_kernels.py      # ctypes wrapper
│   └── benchmark.py       # Performance comparison vs NumPy
├── tests/
│   └── test_kernels.py    # Validation against sklearn/numpy
├── Makefile               # Build configuration
└── README.md              # Documentation
```

### Kernel Functions to Implement

Start with kernels you used in your PhD:

1. **Squared Exponential (RBF) kernel**
   ```
   k(x, x') = σ² exp(-||x - x'||² / 2l²)
   ```

2. **Matérn 5/2 kernel** (you used this in your surrogate model)
   ```
   k(x, x') = σ² (1 + √5r/l + 5r²/3l²) exp(-√5r/l)
   ```
   where r = ||x - x'||

3. **Kernel matrix computation**
   - Given n points, compute the n×n covariance matrix
   - This is where C performance matters

---

## C Concepts You'll Use

Given your assembly background, these will feel familiar:

| C Concept | Assembly Equivalent You Know |
|-----------|------------------------------|
| Pointers (`double *x`) | Memory addresses, indirect addressing |
| `malloc`/`free` | Heap allocation (you managed this manually) |
| Arrays as pointers | Contiguous memory blocks |
| Pass by reference | Passing addresses to subroutines |
| Structs | Data structures in memory |
| Header files (.h) | Like FORTRAN module interfaces |

### Key Syntax to Learn

```c
// Memory allocation
double *matrix = (double *)malloc(n * n * sizeof(double));

// 2D array indexing (row-major, unlike FORTRAN's column-major)
matrix[i * n + j] = value;  // Equivalent to matrix[i][j]

// Pointer arithmetic
double *row_ptr = matrix + i * n;  // Points to start of row i

// Function signature for kernel computation
void rbf_kernel_matrix(
    double *X,      // Input points (n x d matrix, flattened)
    int n,          // Number of points
    int d,          // Dimensionality
    double sigma,   // Signal variance
    double length,  // Length scale
    double *K       // Output kernel matrix (n x n, pre-allocated)
);

// Memory cleanup
free(matrix);
```

---

## Implementation Guide

### Step 1: Basic C Setup (1-2 hours)

Create `kernels.h`:
```c
#ifndef KERNELS_H
#define KERNELS_H

// Squared Exponential (RBF) kernel matrix
void rbf_kernel_matrix(
    const double *X,    // n x d input matrix (row-major)
    int n,              // number of points
    int d,              // dimensionality
    double sigma_sq,    // signal variance (σ²)
    double length_sq,   // length scale squared (l²)
    double *K           // n x n output matrix (pre-allocated)
);

// Matérn 5/2 kernel matrix
void matern52_kernel_matrix(
    const double *X,
    int n,
    int d,
    double sigma_sq,
    double length,
    double *K
);

// Euclidean distance squared between two points
double squared_distance(
    const double *x1,
    const double *x2,
    int d
);

#endif
```

### Step 2: Implement Kernels (2-3 hours)

Create `kernels.c`:
```c
#include <math.h>
#include "kernels.h"

double squared_distance(const double *x1, const double *x2, int d) {
    double sum = 0.0;
    for (int i = 0; i < d; i++) {
        double diff = x1[i] - x2[i];
        sum += diff * diff;
    }
    return sum;
}

void rbf_kernel_matrix(
    const double *X,
    int n,
    int d,
    double sigma_sq,
    double length_sq,
    double *K
) {
    for (int i = 0; i < n; i++) {
        for (int j = i; j < n; j++) {
            // Pointer to row i and row j
            const double *xi = X + i * d;
            const double *xj = X + j * d;
            
            double r_sq = squared_distance(xi, xj, d);
            double k_val = sigma_sq * exp(-r_sq / (2.0 * length_sq));
            
            // Symmetric matrix - set both (i,j) and (j,i)
            K[i * n + j] = k_val;
            K[j * n + i] = k_val;
        }
    }
}

void matern52_kernel_matrix(
    const double *X,
    int n,
    int d,
    double sigma_sq,
    double length,
    double *K
) {
    double sqrt5 = sqrt(5.0);
    
    for (int i = 0; i < n; i++) {
        for (int j = i; j < n; j++) {
            const double *xi = X + i * d;
            const double *xj = X + j * d;
            
            double r = sqrt(squared_distance(xi, xj, d));
            double scaled_r = sqrt5 * r / length;
            
            double k_val = sigma_sq * (1.0 + scaled_r + (scaled_r * scaled_r) / 3.0) 
                          * exp(-scaled_r);
            
            K[i * n + j] = k_val;
            K[j * n + i] = k_val;
        }
    }
}
```

### Step 3: Build as Shared Library (30 mins)

Create `Makefile`:
```makefile
CC = gcc
CFLAGS = -O3 -fPIC -Wall -march=native
LDFLAGS = -shared -lm

# Output shared library
ifeq ($(shell uname), Darwin)
    LIB_EXT = .dylib
else
    LIB_EXT = .so
endif

TARGET = libgpkernels$(LIB_EXT)

all: $(TARGET)

$(TARGET): src/kernels.c
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $^

clean:
	rm -f $(TARGET)

.PHONY: all clean
```

Build with:
```bash
make
```

### Step 4: Python ctypes Wrapper (1-2 hours)

Create `python/gp_kernels.py`:
```python
"""
Python interface to C kernel implementations via ctypes.

This demonstrates Python-C interoperability for performance-critical
numerical computing—a common pattern in production ML systems.
"""

import ctypes
import numpy as np
from pathlib import Path
from typing import Literal

# Load the shared library
_lib_path = Path(__file__).parent.parent / "libgpkernels.so"
_lib = ctypes.CDLL(str(_lib_path))

# Define function signatures
_lib.rbf_kernel_matrix.argtypes = [
    ctypes.POINTER(ctypes.c_double),  # X
    ctypes.c_int,                      # n
    ctypes.c_int,                      # d
    ctypes.c_double,                   # sigma_sq
    ctypes.c_double,                   # length_sq
    ctypes.POINTER(ctypes.c_double),  # K (output)
]
_lib.rbf_kernel_matrix.restype = None

_lib.matern52_kernel_matrix.argtypes = [
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_double,
    ctypes.c_double,
    ctypes.POINTER(ctypes.c_double),
]
_lib.matern52_kernel_matrix.restype = None


def rbf_kernel(
    X: np.ndarray,
    sigma: float = 1.0,
    length: float = 1.0
) -> np.ndarray:
    """
    Compute RBF (Squared Exponential) kernel matrix using C implementation.
    
    Parameters
    ----------
    X : np.ndarray
        Input points, shape (n, d)
    sigma : float
        Signal standard deviation
    length : float
        Length scale
        
    Returns
    -------
    K : np.ndarray
        Kernel matrix, shape (n, n)
    """
    X = np.ascontiguousarray(X, dtype=np.float64)
    n, d = X.shape
    
    # Pre-allocate output
    K = np.empty((n, n), dtype=np.float64)
    
    # Get pointers for C
    X_ptr = X.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    K_ptr = K.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    
    # Call C function
    _lib.rbf_kernel_matrix(
        X_ptr, n, d,
        sigma ** 2,
        length ** 2,
        K_ptr
    )
    
    return K


def matern52_kernel(
    X: np.ndarray,
    sigma: float = 1.0,
    length: float = 1.0
) -> np.ndarray:
    """
    Compute Matérn 5/2 kernel matrix using C implementation.
    
    Parameters
    ----------
    X : np.ndarray
        Input points, shape (n, d)
    sigma : float
        Signal standard deviation
    length : float
        Length scale
        
    Returns
    -------
    K : np.ndarray
        Kernel matrix, shape (n, n)
    """
    X = np.ascontiguousarray(X, dtype=np.float64)
    n, d = X.shape
    
    K = np.empty((n, n), dtype=np.float64)
    
    X_ptr = X.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    K_ptr = K.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    
    _lib.matern52_kernel_matrix(
        X_ptr, n, d,
        sigma ** 2,
        length,
        K_ptr
    )
    
    return K
```

### Step 5: Benchmark Script (1 hour)

Create `python/benchmark.py`:
```python
"""
Benchmark C kernel implementations against pure NumPy/sklearn.

This demonstrates the performance case for dropping to C
in compute-intensive numerical routines.
"""

import numpy as np
import time
from sklearn.gaussian_process.kernels import RBF, Matern
from gp_kernels import rbf_kernel, matern52_kernel


def benchmark_rbf(n_points: int, n_dims: int, n_iterations: int = 10):
    """Compare C vs sklearn RBF kernel computation."""
    
    X = np.random.randn(n_points, n_dims)
    sigma, length = 1.0, 1.0
    
    # Warm-up
    _ = rbf_kernel(X, sigma, length)
    sklearn_kernel = RBF(length_scale=length)
    _ = sklearn_kernel(X)
    
    # Benchmark C implementation
    start = time.perf_counter()
    for _ in range(n_iterations):
        K_c = rbf_kernel(X, sigma, length)
    c_time = (time.perf_counter() - start) / n_iterations
    
    # Benchmark sklearn
    start = time.perf_counter()
    for _ in range(n_iterations):
        K_sklearn = sklearn_kernel(X)
    sklearn_time = (time.perf_counter() - start) / n_iterations
    
    # Validate correctness
    max_diff = np.max(np.abs(K_c - K_sklearn))
    
    return {
        'n_points': n_points,
        'n_dims': n_dims,
        'c_time_ms': c_time * 1000,
        'sklearn_time_ms': sklearn_time * 1000,
        'speedup': sklearn_time / c_time,
        'max_difference': max_diff,
    }


def main():
    print("GP Kernel Benchmark: C vs sklearn")
    print("=" * 60)
    
    test_cases = [
        (100, 5),
        (500, 5),
        (1000, 5),
        (1000, 10),
        (2000, 5),
    ]
    
    print(f"{'n':>6} {'d':>4} {'C (ms)':>10} {'sklearn (ms)':>12} {'Speedup':>8} {'Max Δ':>12}")
    print("-" * 60)
    
    for n, d in test_cases:
        result = benchmark_rbf(n, d)
        print(f"{result['n_points']:>6} {result['n_dims']:>4} "
              f"{result['c_time_ms']:>10.2f} {result['sklearn_time_ms']:>12.2f} "
              f"{result['speedup']:>8.2f}x {result['max_difference']:>12.2e}")


if __name__ == "__main__":
    main()
```

---

## Expected Timeline

| Phase | Activity | Time |
|-------|----------|------|
| 1 | C syntax familiarisation (online tutorial) | 2-3 hours |
| 2 | Set up project structure and Makefile | 1 hour |
| 3 | Implement kernels.c with Claude Code assistance | 2-3 hours |
| 4 | Python ctypes wrapper | 1-2 hours |
| 5 | Benchmark and validate | 1 hour |
| 6 | Documentation and README | 1 hour |
| **Total** | | **8-11 hours** |

This is achievable in a focused weekend.

---

## Learning Resources

### C Fundamentals (Quick References)

1. **Pointer Primer** (30 mins)
   - You already understand memory addressing from assembly
   - Focus on syntax: `*` for dereference, `&` for address-of
   - Array decay: `arr` is equivalent to `&arr[0]`

2. **Memory Allocation** (30 mins)
   - `malloc(size)` returns void pointer to heap memory
   - `free(ptr)` releases it
   - Always check for NULL return

3. **Row-Major vs Column-Major**
   - C uses row-major (unlike FORTRAN's column-major)
   - 2D array `A[i][j]` stored as `A[i * cols + j]`

### Recommended Quick Tutorials

- [Beej's Guide to C](https://beej.us/guide/bgc/) — excellent for experienced programmers
- [C for Python Programmers](https://realpython.com/c-for-python-programmers/) — focuses on differences

---

## How to Present This

### On Your CV

Under **Software Engineering**, add:
```
C for performance-critical numerical routines (GP kernel computation) 
with Python interoperability via ctypes; foundational systems programming 
from Z80 assembly and FORTRAN.
```

### In Interview

*"I implemented Gaussian Process kernel computations in C with a Python ctypes interface—the same kernels I used in my PhD surrogate model work. The motivation was demonstrating Python-C interoperability for performance-critical code paths, which I understand is common practice when optimising ML pipelines. My assembly language background meant the memory model and pointer arithmetic were immediately familiar; the learning curve was primarily syntax."*

If pressed on depth:
*"I'm not claiming ten years of C. But I understand the memory model at the hardware level, and I've demonstrated I can write correct, performant numerical code in C and interface it with Python. That's the pattern that matters for optimising ML systems."*

---

## Stretch Goals (If Time Permits)

1. **OpenMP parallelisation** — add `#pragma omp parallel for` to kernel loops
2. **SIMD vectorisation** — use compiler intrinsics for AVX
3. **Memory-efficient chunked computation** for very large matrices

These would further demonstrate GPU/performance optimisation understanding, though the basic project is sufficient.

---

## Next Steps

1. Set up your C development environment (gcc, make)
2. Work through a 2-hour C syntax primer
3. Use Claude Code to help implement and debug the kernel functions
4. Validate against sklearn
5. Push to GitHub with a clean README

Would you like me to help you start implementing any of these components now?
