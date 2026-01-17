# GP Kernels in C

A C library implementing Gaussian Process kernel computations with Python interoperability via ctypes.

## Overview

This project demonstrates Python-C integration for performance-critical numerical computing. GP kernel matrix computation is O(n²) and often a bottleneck in surrogate model training. By implementing kernels in C and exploiting matrix symmetry, this library achieves 1.3-3x speedup over scikit-learn's implementations.

## Kernels Implemented

**RBF (Squared Exponential)**
```
k(x, x') = σ² exp(-||x - x'||² / 2l²)
```

**Matérn 5/2**
```
k(x, x') = σ² (1 + √5r/l + 5r²/3l²) exp(-√5r/l)
```
where r = ||x - x'||

## Building

Requires gcc and make.

```bash
make
```

This produces `lib_gpkernels.dylib` (macOS) or `lib_gpkernels.dll` (Windows).

## Usage

### Python

```python
import numpy as np
from python.gp_kernels import rbf_kernel, matern52_kernel

X = np.random.rand(100, 5)  # 100 points, 5 dimensions

K_rbf = rbf_kernel(X, sigma=1.0, length_scale=1.0)
K_matern = matern52_kernel(X, sigma=1.0, length_scale=1.0)
```

### Running Benchmarks

```bash
cd python
python benchmark.py
```

## Benchmarks

Performance comparison against scikit-learn (lower is better for time, higher for speedup):

| Kernel | Points | Dims | C (ms) | sklearn (ms) | Speedup |
|--------|--------|------|--------|--------------|---------|
| RBF    | 100    | 5    | 0.02   | 0.03         | 1.5x    |
| RBF    | 500    | 5    | 0.45   | 0.57         | 1.3x    |
| RBF    | 1000   | 5    | 1.74   | 2.43         | 1.4x    |
| Matérn | 100    | 5    | 0.02   | 0.07         | 3.2x    |
| Matérn | 500    | 5    | 0.46   | 0.69         | 1.5x    |
| Matérn | 1000   | 5    | 1.83   | 2.81         | 1.5x    |

Performance gains come from exploiting kernel matrix symmetry (computing only the upper triangle).

## Project Structure

```
gp_kernel/
├── src/
│   ├── kernels.c      # Kernel implementations
│   └── kernels.h      # Header file
├── python/
│   ├── gp_kernels.py  # ctypes wrapper
│   └── benchmark.py   # Performance comparison
├── Makefile           # Build configuration
└── README.md
```

## Dependencies

**Build:** gcc, make

**Python:** numpy, scikit-learn (for benchmarking only)

## License

MIT
