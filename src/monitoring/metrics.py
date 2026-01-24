"""Metrics calculation for Conway's Game of Life benchmarking."""

from typing import Dict, Optional


class MetricCollector:
    """Collects and calculates performance metrics for simulations."""
    
    @staticmethod
    def calculate_mcups(
        grid_width: int,
        grid_height: int,
        generations: int,
        elapsed_time: float
    ) -> float:
        """Calculate Million Cell Updates Per Second (MCUPS).
        
        MCUPS = (grid_width * grid_height * generations) / (elapsed_time * 1e6)
        
        Args:
            grid_width: Width of the grid in cells
            grid_height: Height of the grid in cells
            generations: Number of generations simulated
            elapsed_time: Time taken in seconds
            
        Returns:
            MCUPS value (float)
        """
        if elapsed_time <= 0:
            return 0.0
        
        total_cell_updates = grid_width * grid_height * generations
        mcups = total_cell_updates / (elapsed_time * 1e6)
        return mcups
    
    @staticmethod
    def calculate_speedup(
        baseline_time: float,
        optimized_time: float
    ) -> float:
        """Calculate speedup factor compared to baseline.
        
        Args:
            baseline_time: Time taken by baseline implementation (seconds)
            optimized_time: Time taken by optimized implementation (seconds)
            
        Returns:
            Speedup factor (e.g., 2.0 means 2x faster)
        """
        if optimized_time <= 0:
            return 0.0
        if baseline_time <= 0:
            return float('inf')
        return baseline_time / optimized_time
    
    @staticmethod
    def format_mcups(mcups: float) -> str:
        """Format MCUPS value for human-readable display.
        
        Args:
            mcups: MCUPS value to format
            
        Returns:
            Formatted string (e.g., "520.5 MCUPS" or "0.8 MCUPS")
        """
        if mcups >= 1000:
            return f"{mcups / 1000:.2f} GCUPS"
        elif mcups >= 1:
            return f"{mcups:.2f} MCUPS"
        else:
            return f"{mcups * 1000:.2f} kCUPS"
    
    @staticmethod
    def format_time(seconds: float) -> str:
        """Format time duration for human-readable display.
        
        Args:
            seconds: Time in seconds
            
        Returns:
            Formatted string (e.g., "1.2s", "145.0s", "2.5m")
        """
        if seconds < 1:
            return f"{seconds * 1000:.1f}ms"
        elif seconds < 60:
            return f"{seconds:.2f}s"
        elif seconds < 3600:
            minutes = seconds / 60
            return f"{minutes:.1f}m"
        else:
            hours = seconds / 3600
            return f"{hours:.2f}h"
    
    @staticmethod
    def format_speedup(speedup: float) -> str:
        """Format speedup factor for human-readable display.
        
        Args:
            speedup: Speedup factor
            
        Returns:
            Formatted string (e.g., "2.5x", "140.0x", "∞x")
        """
        if speedup == float('inf'):
            return "∞x"
        elif speedup >= 1000:
            return f"{speedup / 1000:.1f}kx"
        elif speedup >= 1:
            return f"{speedup:.1f}x"
        else:
            return f"{speedup:.3f}x"
    
    @staticmethod
    def calculate_efficiency(
        mcups: float,
        theoretical_max: float
    ) -> float:
        """Calculate efficiency as percentage of theoretical maximum.
        
        Args:
            mcups: Actual MCUPS achieved
            theoretical_max: Theoretical maximum MCUPS
            
        Returns:
            Efficiency percentage (0.0 to 100.0)
        """
        if theoretical_max <= 0:
            return 0.0
        return min(100.0, (mcups / theoretical_max) * 100.0)
