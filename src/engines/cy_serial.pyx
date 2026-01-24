"""Cython serial implementation of Conway's Game of Life.

This engine uses compiled Cython code with direct memory access
and GIL release for maximum single-threaded performance.
"""

# cython: boundscheck=False
# cython: wraparound=False
# cython: initializedcheck=False
# cython: cdivision=True

import time
import numpy as np
cimport numpy as cnp
from libc.stdlib cimport malloc, free
from typing import Optional
from src.core.interface import SimulationEngine

# NumPy must be initialized
cnp.import_array()


cdef void _compute_next_generation_core(
    const signed char[:, :] grid_in,
    signed char[:, :] grid_out,
    int height,
    int width
) nogil:
    """Core computation function that runs without GIL.
    
    Uses ghost cell padding to avoid boundary checks in hot loop.
    The input grid should have padding (height+2, width+2).
    """
    cdef int y, x, ny, nx
    cdef int neighbors
    cdef int dy, dx
    
    # Process inner grid (skip padding)
    for y in range(1, height + 1):
        for x in range(1, width + 1):
            # Count neighbors (no boundary checks needed due to padding)
            neighbors = 0
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    if dx == 0 and dy == 0:
                        continue
                    ny = y + dy
                    nx = x + dx
                    neighbors += grid_in[ny, nx]
            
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


class CythonSerialEngine(SimulationEngine):
    """Cython serial implementation with ghost cell padding and GIL release."""
    
    # Note: Using regular attributes (not cdef) to allow Python class inheritance
    # Performance is maintained through typed memoryviews in the computation functions
    
    def __init__(self):
        """Initialize the Cython serial engine."""
        SimulationEngine.__init__(self)
        self._grid = None
        self._original_grid = None
        self._grid_padded = None
        self._grid_padded_out = None
        self._height = 0
        self._width = 0
    
    def load_grid(self, grid_data: np.ndarray) -> None:
        """Load initial grid state with ghost cell padding.
        
        Args:
            grid_data: 2D NumPy array of int8 values (0 = dead, 1 = alive)
        """
        self._validate_grid(grid_data)
        
        self._height, self._width = grid_data.shape
        self._grid = grid_data.copy()
        self._original_grid = grid_data.copy()
        
        # Create padded grids (height+2, width+2) with zero padding
        self._grid_padded = np.zeros(
            (self._height + 2, self._width + 2),
            dtype=np.int8
        )
        self._grid_padded[1:-1, 1:-1] = grid_data
        
        self._grid_padded_out = np.zeros_like(self._grid_padded)
    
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
            # Swap buffers
            grid_in_view = self._grid_padded
            grid_out_view = self._grid_padded_out
            
            # Compute next generation (releases GIL)
            with nogil:
                _compute_next_generation_core(
                    grid_in_view,
                    grid_out_view,
                    height,
                    width
                )
            
            # Swap buffers for next iteration
            self._grid_padded, self._grid_padded_out = (
                self._grid_padded_out,
                self._grid_padded
            )
            
            # Copy inner grid back to main grid (for get_grid())
            self._grid = self._grid_padded[1:-1, 1:-1].copy()
        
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
