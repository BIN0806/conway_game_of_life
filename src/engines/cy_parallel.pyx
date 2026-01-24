"""Cython parallel implementation of Conway's Game of Life with OpenMP.

This is the "Ferrari" engine - the highest performance implementation
using OpenMP parallelism, ghost cells, and double buffering.
"""

# cython: boundscheck=False
# cython: wraparound=False
# cython: initializedcheck=False
# cython: cdivision=True

import time
import numpy as np
cimport numpy as cnp
from cython.parallel import prange
from typing import Optional
from src.core.interface import SimulationEngine

# NumPy must be initialized
cnp.import_array()


cdef void _compute_next_generation_parallel(
    const signed char[:, :] grid_in,
    signed char[:, :] grid_out,
    int height,
    int width
) nogil:
    """Parallel computation function using OpenMP.
    
    Uses prange for static scheduling across rows.
    Ghost cell padding eliminates boundary checks.
    """
    cdef int y, x, ny, nx
    cdef int neighbors
    cdef int dy, dx
    
    # Parallelize over rows (static scheduling for predictable chunks)
    for y in prange(1, height + 1, schedule='static', nogil=True):
        for x in range(1, width + 1):
            # Count neighbors (no boundary checks needed due to padding)
            # Declare neighbors as local to avoid OpenMP reduction issues
            neighbors = (
                grid_in[y-1, x-1] + grid_in[y-1, x] + grid_in[y-1, x+1] +
                grid_in[y, x-1] + grid_in[y, x+1] +
                grid_in[y+1, x-1] + grid_in[y+1, x] + grid_in[y+1, x+1]
            )
            
            # Apply Conway's rules
            if grid_in[y, x] == 1:
                # Live cell
                if neighbors == 2 or neighbors == 3:
                    grid_out[y, x] = 1
                else:
                    grid_out[y, x] = 0
            else:
                # Dead cell
                if neighbors == 3:
                    grid_out[y, x] = 1
                else:
                    grid_out[y, x] = 0


class CythonParallelEngine(SimulationEngine):
    """Cython parallel implementation with OpenMP and double buffering."""
    
    # Note: Using regular attributes (not cdef) to allow Python class inheritance
    # Performance is maintained through typed memoryviews and OpenMP in computation functions
    
    def __init__(self):
        """Initialize the Cython parallel engine."""
        SimulationEngine.__init__(self)
        self._grid = None
        self._original_grid = None
        self._grid_padded_a = None
        self._grid_padded_b = None
        self._height = 0
        self._width = 0
        self._use_buffer_a = True
    
    def load_grid(self, grid_data: np.ndarray) -> None:
        """Load initial grid state with ghost cell padding.
        
        Args:
            grid_data: 2D NumPy array of int8 values (0 = dead, 1 = alive)
        """
        self._validate_grid(grid_data)
        
        self._height, self._width = grid_data.shape
        self._grid = grid_data.copy()
        self._original_grid = grid_data.copy()
        
        # Create double buffers with padding (height+2, width+2)
        self._grid_padded_a = np.zeros(
            (self._height + 2, self._width + 2),
            dtype=np.int8
        )
        self._grid_padded_b = np.zeros(
            (self._height + 2, self._width + 2),
            dtype=np.int8
        )
        
        # Initialize buffer A with grid data
        self._grid_padded_a[1:-1, 1:-1] = grid_data
        self._use_buffer_a = True
    
    def step(self, generations: int) -> float:
        """Run simulation for specified number of generations.
        
        Args:
            generations: Number of generations to simulate
            
        Returns:
            Time taken in seconds (float)
        """
        if self._grid is None:
            raise ValueError("Grid must be loaded before stepping")
        if generations < 1:
            raise ValueError("Generations must be at least 1")
        
        start_time = time.perf_counter()
        
        cdef const signed char[:, :] grid_in_view
        cdef signed char[:, :] grid_out_view
        cdef int height = self._height
        cdef int width = self._width
        
        for _ in range(generations):
            # Double buffering: read from one, write to other
            if self._use_buffer_a:
                grid_in_view = self._grid_padded_a
                grid_out_view = self._grid_padded_b
            else:
                grid_in_view = self._grid_padded_b
                grid_out_view = self._grid_padded_a
            
            # Compute next generation in parallel (releases GIL)
            with nogil:
                _compute_next_generation_parallel(
                    grid_in_view,
                    grid_out_view,
                    height,
                    width
                )
            
            # Swap buffers for next iteration
            self._use_buffer_a = not self._use_buffer_a
            
            # Copy inner grid back to main grid (for get_grid())
            if self._use_buffer_a:
                self._grid = self._grid_padded_a[1:-1, 1:-1].copy()
            else:
                self._grid = self._grid_padded_b[1:-1, 1:-1].copy()
        
        end_time = time.perf_counter()
        return end_time - start_time
    
    def get_grid(self) -> np.ndarray:
        """Get current grid state.
        
        Returns:
            2D NumPy array of int8 values representing current state
        """
        if self._grid is None:
            raise ValueError("Grid not loaded")
        return self._grid.copy()
