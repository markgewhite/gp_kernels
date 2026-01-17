"""
Python interface for Gaussian Process kernels.

This demonstrates Python-C interoperability for 
high-performance computing, a common pattern in production ML systems.
It uses ctypes to wrap a C library.
"""

import ctypes
import numpy as np
from pathlib import Path
from typing import Literal

# Load the shared C library
_lib_path = Path(__file__).parent.parent / "build" / "lib_gpkernels.dylib"
_lib = ctypes.CDLL(str(_lib_path))

# Define functions signatures
_lib.rbf_kernel.argtypes = [
    ctypes.POINTER(ctypes.c_double), # x
    ctypes.c_int,                    # n
    ctypes.c_int,                    # d
    ctypes.c_double,                 # sigma
    ctypes.c_double,                 # length_scale
    ctypes.POINTER(ctypes.c_double)  # K (output)
]
_lib.rbf_kernel.restype = None

_lib.matern52_kernel.argtypes = [
    ctypes.POINTER(ctypes.c_double), # x
    ctypes.c_int,                    # n
    ctypes.c_int,                    # d
    ctypes.c_double,                 # sigma
    ctypes.c_double,                 # length_scale
    ctypes.POINTER(ctypes.c_double)  # K (output)
]
_lib.matern52_kernel.restype = None

def rbf_kernel(x: np.ndarray, 
               sigma: float, 
               length_scale: float) -> np.ndarray:

    n, d = x.shape
    K = np.zeros((n, n), dtype=np.float64)
    _lib.rbf_kernel(
        x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n,
        d,
        sigma,
        length_scale,
        K.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    )
    return K

def matern52_kernel(x: np.ndarray, 
                  sigma: float, 
                  length_scale: float) -> np.ndarray:
    n, d = x.shape
    K = np.zeros((n, n), dtype=np.float64)

    _lib.matern52_kernel(
        x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n,
        d,
        sigma,
        length_scale,
        K.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    )

    return K