"""NumPy vectorized implementation of Conway's Game of Life.

This engine leverages NumPy's vectorized operations and SIMD
instructions for improved performance over the naive Python implementation.
"""

import time
import numpy as np
from typing import Optional
from scipy.signal import convolve2d
from src.core.interface import SimulationEngine


class NumPyVectorizedEngine(SimulationEngine):
    """NumPy vectorized implementation of Conway's Game of Life.
    
    Uses convolution to count neighbors efficiently, leveraging
    NumPy's SIMD optimizations and vectorized operations.
    """
    
    def __init__(self):
        """Initialize the NumPy vectorized engine."""
        super().__init__()
        self._grid: Optional[np.ndarray] = None
        self._original_grid: Optional[np.ndarray] = None
        
        # Convolution kernel for neighbor counting
        # This kernel counts all 8 neighbors around a cell
        self._neighbor_kernel = np.array([
            [1, 1, 1],
            [1, 0, 1],
            [1, 1, 1]
        ], dtype=np.int8)
    
    def load_grid(self, grid_data: np.ndarray) -> None:
        """Load initial grid state.
        
        Args:
            grid_data: 2D NumPy array of int8 values (0 = dead, 1 = alive)
        """
        self._validate_grid(grid_data)
        self._grid = grid_data.copy()
        self._original_grid = grid_data.copy()
    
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
        
        for _ in range(generations):
            self._grid = self._compute_next_generation(self._grid)
        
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
    
    def _compute_next_generation(self, grid: np.ndarray) -> np.ndarray:
        """Compute next generation using vectorized operations.
        
        Uses convolution to count neighbors efficiently, then applies
        Conway's rules using NumPy boolean operations.
        
        Args:
            grid: Current grid state
            
        Returns:
            Next generation grid state
        """
        # Count neighbors using convolution
        # mode='same' keeps output size same as input
        # boundary='fill' handles edges by padding with zeros
        neighbor_count = convolve2d(
            grid,
            self._neighbor_kernel,
            mode='same',
            boundary='fill',
            fillvalue=0
        )
        
        # Apply Conway's rules using vectorized operations
        # Rule 1: Live cell with 2 or 3 neighbors survives
        survives = (grid == 1) & ((neighbor_count == 2) | (neighbor_count == 3))
        
        # Rule 2: Dead cell with exactly 3 neighbors becomes alive
        born = (grid == 0) & (neighbor_count == 3)
        
        # Combine rules
        new_grid = (survives | born).astype(np.int8)
        
        return new_grid
