"""Abstract base class for Conway's Game of Life simulation engines."""

from abc import ABC, abstractmethod
from typing import Optional
import numpy as np


class SimulationEngine(ABC):
    """Abstract base class defining the interface for all simulation engines.
    
    All engines must implement this interface to ensure consistent benchmarking
    and swappable implementations.
    """
    
    def __init__(self):
        """Initialize the engine with empty grid."""
        self._grid: Optional[np.ndarray] = None
        self._original_grid: Optional[np.ndarray] = None
    
    @abstractmethod
    def load_grid(self, grid_data: np.ndarray) -> None:
        """Load initial grid state into the engine.
        
        Args:
            grid_data: 2D NumPy array of int8 values (0 = dead, 1 = alive)
        """
        pass
    
    @abstractmethod
    def step(self, generations: int) -> float:
        """Run simulation for specified number of generations.
        
        Args:
            generations: Number of generations to simulate
            
        Returns:
            Time taken in seconds (float)
        """
        pass
    
    @abstractmethod
    def get_grid(self) -> np.ndarray:
        """Get current grid state.
        
        Returns:
            2D NumPy array of int8 values representing current state
        """
        pass
    
    def reset(self) -> None:
        """Reset grid to original loaded state."""
        if self._original_grid is not None:
            self.load_grid(self._original_grid.copy())
    
    def _validate_grid(self, grid_data: np.ndarray) -> None:
        """Validate grid data format.
        
        Args:
            grid_data: Grid to validate
            
        Raises:
            ValueError: If grid format is invalid
        """
        if not isinstance(grid_data, np.ndarray):
            raise ValueError("Grid must be a NumPy array")
        if grid_data.ndim != 2:
            raise ValueError("Grid must be 2-dimensional")
        if grid_data.dtype != np.int8:
            raise ValueError("Grid must be int8 dtype")
        if grid_data.size == 0:
            raise ValueError("Grid cannot be empty")
