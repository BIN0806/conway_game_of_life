"""Configuration loading and validation for benchmarking."""

import yaml
import os
from typing import Dict, Any, Optional
from pathlib import Path


class ConfigLoader:
    """Loads and validates YAML configuration files."""
    
    # Maximum grid size to prevent OOM
    MAX_GRID_SIZE = 30000
    
    # Maximum generations to prevent excessive runtime
    MAX_GENERATIONS = 100000
    
    @staticmethod
    def load_config(config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file.
        
        Uses safe YAML loading to prevent code execution.
        
        Args:
            config_path: Path to YAML configuration file
            
        Returns:
            Dictionary containing configuration
            
        Raises:
            FileNotFoundError: If config file doesn't exist
            ValueError: If config is invalid
        """
        config_file = Path(config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        with open(config_file, 'r') as f:
            # Use safe_load to prevent code execution
            config = yaml.safe_load(f)
        
        if config is None:
            raise ValueError("Configuration file is empty")
        
        # Validate and set defaults
        ConfigLoader._validate_config(config)
        ConfigLoader._apply_defaults(config)
        
        return config
    
    @staticmethod
    def _validate_config(config: Dict[str, Any]) -> None:
        """Validate configuration values.
        
        Args:
            config: Configuration dictionary
            
        Raises:
            ValueError: If configuration is invalid
        """
        # Validate grid configuration
        if "grid" not in config:
            raise ValueError("Configuration must contain 'grid' section")
        
        grid = config["grid"]
        width = grid.get("width", 0)
        height = grid.get("height", 0)
        
        if width <= 0 or height <= 0:
            raise ValueError("Grid width and height must be positive")
        
        if width > ConfigLoader.MAX_GRID_SIZE or height > ConfigLoader.MAX_GRID_SIZE:
            raise ValueError(
                f"Grid size exceeds maximum ({ConfigLoader.MAX_GRID_SIZE}x{ConfigLoader.MAX_GRID_SIZE})"
            )
        
        # Validate simulation configuration
        if "simulation" not in config:
            raise ValueError("Configuration must contain 'simulation' section")
        
        simulation = config["simulation"]
        generations = simulation.get("generations", 0)
        
        if generations <= 0:
            raise ValueError("Generations must be positive")
        
        if generations > ConfigLoader.MAX_GENERATIONS:
            raise ValueError(
                f"Generations exceeds maximum ({ConfigLoader.MAX_GENERATIONS})"
            )
        
        # Validate distribution
        distribution = grid.get("initial_distribution", "uniform")
        if distribution not in ["uniform", "gaussian", "pattern"]:
            raise ValueError(
                f"Unknown distribution: {distribution}. "
                "Must be 'uniform', 'gaussian', or 'pattern'"
            )
        
        # Validate engines list
        if "engines" in config:
            engines = config["engines"]
            if not isinstance(engines, list):
                raise ValueError("Engines must be a list")
            if len(engines) == 0:
                raise ValueError("At least one engine must be specified")
    
    @staticmethod
    def _apply_defaults(config: Dict[str, Any]) -> None:
        """Apply default values to configuration.
        
        Args:
            config: Configuration dictionary (modified in place)
        """
        # Default grid values
        grid = config.setdefault("grid", {})
        grid.setdefault("initial_distribution", "uniform")
        grid.setdefault("distribution_params", {})
        
        # Default simulation values
        simulation = config.setdefault("simulation", {})
        simulation.setdefault("headless", True)
        
        # Default engines (all available)
        config.setdefault("engines", ["py_naive", "py_numpy", "cy_serial", "cy_parallel", "py_nogil"])
        
        # Default monitoring values
        monitoring = config.setdefault("monitoring", {})
        monitoring.setdefault("collect_system_stats", True)
        monitoring.setdefault("sample_interval", 0.1)
        
        # Default output values
        output = config.setdefault("output", {})
        output.setdefault("generate_json_report", True)
        output.setdefault("generate_html_report", False)
        output.setdefault("report_directory", "data/reports")
    
    @staticmethod
    def create_default_config() -> Dict[str, Any]:
        """Create a default configuration dictionary.
        
        Returns:
            Default configuration dictionary
        """
        return {
            "grid": {
                "width": 512,
                "height": 512,
                "initial_distribution": "uniform",
                "distribution_params": {
                    "density": 0.3
                }
            },
            "simulation": {
                "generations": 100,
                "headless": True
            },
            "engines": ["py_naive", "py_numpy"],
            "monitoring": {
                "collect_system_stats": True,
                "sample_interval": 0.1
            },
            "output": {
                "generate_json_report": True,
                "generate_html_report": False,
                "report_directory": "data/reports"
            }
        }
