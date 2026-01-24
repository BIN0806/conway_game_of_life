"""Factory for creating initial grid distributions for Conway's Game of Life."""

import numpy as np
from typing import Tuple, Optional


class GridFactory:
    """Factory class for generating initial grid distributions."""
    
    @staticmethod
    def create_uniform(width: int, height: int, density: float) -> np.ndarray:
        """Create uniform random distribution of cells.
        
        Args:
            width: Grid width in cells
            height: Grid height in cells
            density: Probability of cell being alive (0.0 to 1.0)
            
        Returns:
            2D NumPy array of int8 values (0 = dead, 1 = alive)
        """
        if not 0.0 <= density <= 1.0:
            raise ValueError("Density must be between 0.0 and 1.0")
        if width <= 0 or height <= 0:
            raise ValueError("Width and height must be positive")
        
        grid = np.random.random((height, width))
        return (grid < density).astype(np.int8)
    
    @staticmethod
    def create_gaussian(
        width: int,
        height: int,
        center: Tuple[int, int],
        std: float
    ) -> np.ndarray:
        """Create Gaussian cluster distribution of cells.
        
        Useful for stress-testing cache locality and memory access patterns.
        
        Args:
            width: Grid width in cells
            height: Grid height in cells
            center: (x, y) center coordinates of the cluster
            std: Standard deviation of the Gaussian distribution
            
        Returns:
            2D NumPy array of int8 values (0 = dead, 1 = alive)
        """
        if width <= 0 or height <= 0:
            raise ValueError("Width and height must be positive")
        if std <= 0:
            raise ValueError("Standard deviation must be positive")
        
        y_coords, x_coords = np.ogrid[:height, :width]
        
        # Calculate distance from center
        dist_squared = (x_coords - center[0]) ** 2 + (y_coords - center[1]) ** 2
        
        # Gaussian probability
        probability = np.exp(-dist_squared / (2 * std ** 2))
        
        # Threshold to create sparse distribution
        threshold = np.random.random((height, width))
        grid = (probability > threshold).astype(np.int8)
        
        return grid
    
    @staticmethod
    def create_from_pattern(pattern: str) -> np.ndarray:
        """Create grid from known Conway's Game of Life patterns.
        
        Args:
            pattern: Pattern name (e.g., "glider", "blinker", "beacon")
            
        Returns:
            2D NumPy array of int8 values (0 = dead, 1 = alive)
            
        Raises:
            ValueError: If pattern name is unknown
        """
        patterns = {
            "glider": np.array([
                [0, 1, 0],
                [0, 0, 1],
                [1, 1, 1]
            ], dtype=np.int8),
            "blinker": np.array([
                [0, 0, 0],
                [1, 1, 1],
                [0, 0, 0]
            ], dtype=np.int8),
            "beacon": np.array([
                [1, 1, 0, 0],
                [1, 1, 0, 0],
                [0, 0, 1, 1],
                [0, 0, 1, 1]
            ], dtype=np.int8),
            "toad": np.array([
                [0, 1, 1, 1],
                [1, 1, 1, 0]
            ], dtype=np.int8),
            "pulsar": np.array([
                [0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1],
                [1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1],
                [1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1],
                [0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0],
                [1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1],
                [1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1],
                [1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0]
            ], dtype=np.int8),
        }
        
        if pattern.lower() not in patterns:
            available = ", ".join(patterns.keys())
            raise ValueError(f"Unknown pattern '{pattern}'. Available: {available}")
        
        return patterns[pattern.lower()].copy()
    
    @staticmethod
    def create_empty(width: int, height: int) -> np.ndarray:
        """Create empty grid (all dead cells).
        
        Args:
            width: Grid width in cells
            height: Grid height in cells
            
        Returns:
            2D NumPy array of int8 values (all zeros)
        """
        if width <= 0 or height <= 0:
            raise ValueError("Width and height must be positive")
        
        return np.zeros((height, width), dtype=np.int8)
