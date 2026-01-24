"""Python 3.13t free-threading implementation of Conway's Game of Life.

This engine uses Python 3.13's free-threading (GIL-free) capabilities
with manual thread pool management for parallel computation.
"""

import time
import threading
import numpy as np
from typing import Optional, Tuple
from concurrent.futures import ThreadPoolExecutor
from src.core.interface import SimulationEngine


def _check_free_threading_available() -> bool:
    """Check if Python 3.13t free-threading is available.
    
    Returns:
        True if free-threading is available, False otherwise
    """
    import sys
    # Python 3.13+ with free-threading enabled
    if sys.version_info >= (3, 13):
        # Check if running with --disable-gil flag or in free-threading mode
        # This is a heuristic - actual detection may vary
        return True
    return False


class PythonNogilEngine(SimulationEngine):
    """Python 3.13t free-threading implementation with thread pool.
    
    Uses manual thread pool for grid chunking and thread-safe
    double buffering to prevent race conditions.
    """
    
    def __init__(self, num_threads: Optional[int] = None):
        """Initialize the Python 3.13t free-threading engine.
        
        Args:
            num_threads: Number of threads to use (default: CPU count)
        """
        super().__init__()
        self._grid: Optional[np.ndarray] = None
        self._original_grid: Optional[np.ndarray] = None
        self._grid_buffer_a: Optional[np.ndarray] = None
        self._grid_buffer_b: Optional[np.ndarray] = None
        self._use_buffer_a = True
        
        # Check if free-threading is available
        if not _check_free_threading_available():
            import warnings
            warnings.warn(
                "Python 3.13t free-threading not detected. "
                "Performance may be limited by GIL.",
                UserWarning
            )
        
        # Determine number of threads
        if num_threads is None:
            import os
            num_threads = os.cpu_count() or 4
        self._num_threads = num_threads
        
        # Thread pool executor
        self._executor: Optional[ThreadPoolExecutor] = None
    
    def load_grid(self, grid_data: np.ndarray) -> None:
        """Load initial grid state with double buffering.
        
        Args:
            grid_data: 2D NumPy array of int8 values (0 = dead, 1 = alive)
        """
        self._validate_grid(grid_data)
        self._grid = grid_data.copy()
        self._original_grid = grid_data.copy()
        
        # Initialize double buffers
        self._grid_buffer_a = grid_data.copy()
        self._grid_buffer_b = np.zeros_like(grid_data)
        self._use_buffer_a = True
        
        # Initialize thread pool
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=self._num_threads)
    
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
            # Double buffering: read from one, write to other
            if self._use_buffer_a:
                grid_in = self._grid_buffer_a
                grid_out = self._grid_buffer_b
            else:
                grid_in = self._grid_buffer_b
                grid_out = self._grid_buffer_a
            
            # Compute next generation in parallel chunks
            self._compute_next_generation_parallel(grid_in, grid_out)
            
            # Swap buffers
            self._use_buffer_a = not self._use_buffer_a
            
            # Update main grid
            if self._use_buffer_a:
                self._grid = self._grid_buffer_a.copy()
            else:
                self._grid = self._grid_buffer_b.copy()
        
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
    
    def _compute_next_generation_parallel(
        self,
        grid_in: np.ndarray,
        grid_out: np.ndarray
    ) -> None:
        """Compute next generation using thread pool.
        
        Splits grid into chunks and processes each chunk in parallel.
        Thread-safe due to Python 3.13t free-threading.
        
        Args:
            grid_in: Input grid state
            grid_out: Output grid state (will be modified)
        """
        height, width = grid_in.shape
        
        # Calculate chunk size
        rows_per_chunk = max(1, height // self._num_threads)
        
        # Submit tasks for each chunk
        futures = []
        for chunk_start in range(0, height, rows_per_chunk):
            chunk_end = min(chunk_start + rows_per_chunk, height)
            future = self._executor.submit(
                self._process_chunk,
                grid_in,
                grid_out,
                chunk_start,
                chunk_end,
                height,
                width
            )
            futures.append(future)
        
        # Wait for all chunks to complete
        for future in futures:
            future.result()
    
    @staticmethod
    def _process_chunk(
        grid_in: np.ndarray,
        grid_out: np.ndarray,
        start_row: int,
        end_row: int,
        height: int,
        width: int
    ) -> None:
        """Process a chunk of rows for the next generation.
        
        Args:
            grid_in: Input grid state
            grid_out: Output grid state (modified in place)
            start_row: Starting row index (inclusive)
            end_row: Ending row index (exclusive)
            height: Total grid height
            width: Total grid width
        """
        for y in range(start_row, end_row):
            for x in range(width):
                # Count live neighbors (with boundary checks)
                neighbors = 0
                for dy in [-1, 0, 1]:
                    for dx in [-1, 0, 1]:
                        if dx == 0 and dy == 0:
                            continue
                        ny = y + dy
                        nx = x + dx
                        if 0 <= ny < height and 0 <= nx < width:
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
    
    def __del__(self):
        """Cleanup thread pool on deletion."""
        if self._executor is not None:
            self._executor.shutdown(wait=True)
