"""Naive Python implementation of Conway's Game of Life.

This is the baseline reference implementation with no optimizations.
Used for performance comparison against optimized engines.
"""

import time
import numpy as np
from typing import Optional
from src.core.interface import SimulationEngine


class PythonNaiveEngine(SimulationEngine):
    """Pure Python double-loop implementation of Conway's Game of Life.
    
    This engine serves as the baseline for performance comparison.
    No optimizations are applied - it's a straightforward reference
    implementation of the Game of Life rules.
    """
    
    def __init__(self):
        """Initialize the naive Python engine."""
        super().__init__()
        self._grid: Optional[np.ndarray] = None
        self._original_grid: Optional[np.ndarray] = None
    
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
        """Compute next generation using Conway's Game of Life rules.
        
        Rules:
        1. Any live cell with 2 or 3 live neighbors survives
        2. Any dead cell with exactly 3 live neighbors becomes alive
        3. All other cells die or stay dead
        
        Args:
            grid: Current grid state
            
        Returns:
            Next generation grid state
        """
        height, width = grid.shape
        new_grid = np.zeros_like(grid)
        
        for y in range(height):
            for x in range(width):
                # Count live neighbors (including boundary conditions)
                neighbors = 0
                for dy in [-1, 0, 1]:
                    for dx in [-1, 0, 1]:
                        if dx == 0 and dy == 0:
                            continue
                        ny = y + dy
                        nx = x + dx
                        if 0 <= ny < height and 0 <= nx < width:
                            neighbors += grid[ny, nx]
                
                # Apply Conway's rules
                if grid[y, x] == 1:
                    # Live cell
                    if neighbors == 2 or neighbors == 3:
                        new_grid[y, x] = 1
                else:
                    # Dead cell
                    if neighbors == 3:
                        new_grid[y, x] = 1
        
        return new_grid
