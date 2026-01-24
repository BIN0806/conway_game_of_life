"""Setup script for Conway's Game of Life HPC Benchmarking Suite."""

from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy
import sys
import os

# Platform-specific OpenMP detection
def get_openmp_flags():
    """Detect OpenMP compiler flags based on platform."""
    if sys.platform.startswith('win'):
        # Windows (MSVC)
        return {
            'compile_args': ['/openmp'],
            'link_args': ['/openmp']
        }
    elif sys.platform == 'darwin':
        # macOS - need libomp
        import subprocess
        import os
        try:
            # Try to find libomp via homebrew
            result = subprocess.run(
                ['brew', '--prefix', 'libomp'],
                capture_output=True,
                text=True,
                check=True
            )
            libomp_prefix = result.stdout.strip()
            
            # Verify the directory actually exists
            if os.path.exists(libomp_prefix) and os.path.exists(f'{libomp_prefix}/include/omp.h'):
                return {
                    'compile_args': [
                        '-Xpreprocessor', '-fopenmp',
                        f'-I{libomp_prefix}/include'
                    ],
                    'link_args': [
                        f'-L{libomp_prefix}/lib', '-lomp'
                    ]
                }
            else:
                raise FileNotFoundError("libomp directory exists but omp.h not found")
        except (subprocess.CalledProcessError, FileNotFoundError):
            # libomp not found - return empty flags (will skip parallel engine)
            print("WARNING: libomp not found. cy_parallel engine will not be built.")
            print("Install with: brew install libomp")
            return {
                'compile_args': [],
                'link_args': []
            }
    else:
        # Linux (GCC typically has OpenMP)
        return {
            'compile_args': ['-fopenmp'],
            'link_args': ['-fopenmp']
        }

# Get OpenMP flags
openmp_config = get_openmp_flags()
openmp_compile_args = openmp_config['compile_args']
openmp_link_args = openmp_config['link_args']

# Define Cython extensions
extensions = [
    Extension(
        "src.engines.cy_serial",
        ["src/engines/cy_serial.pyx"],
        include_dirs=[numpy.get_include()],
        extra_compile_args=[],  # Serial engine doesn't need OpenMP
        extra_link_args=[],
        language="c"
    ),
]

# Only add parallel engine if OpenMP is available
# On macOS, skip if libomp wasn't found (empty flags)
# On other platforms, OpenMP should be available
if openmp_compile_args:
    extensions.append(
        Extension(
            "src.engines.cy_parallel",
            ["src/engines/cy_parallel.pyx"],
            include_dirs=[numpy.get_include()],
            extra_compile_args=openmp_compile_args,  # Parallel engine needs OpenMP
            extra_link_args=openmp_link_args,
            language="c"
        )
    )
else:
    print("Skipping cy_parallel engine build (OpenMP not available)")

setup(
    name="conway-life-bench",
    version="0.1.0",
    description="High-performance Conway's Game of Life benchmarking suite",
    author="",
    packages=[
        "src",
        "src.core",
        "src.engines",
        "src.monitoring",
        "src.ui",
    ],
    ext_modules=cythonize(
        extensions,
        compiler_directives={
            'boundscheck': False,
            'wraparound': False,
            'initializedcheck': False,
            'language_level': "3"
        }
    ),
    include_dirs=[numpy.get_include()],
    install_requires=[
        "numpy>=1.24.0",
        "cython>=3.0.0",
        "rich>=13.0.0",
        "streamlit>=1.28.0",
        "psutil>=5.9.0",
        "pyyaml>=6.0",
        "scipy>=1.10.0",
    ],
    python_requires=">=3.12",
)
