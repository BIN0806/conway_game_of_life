"""Simulation engine implementations for Conway's Game of Life."""

from typing import Dict, Type, Optional, List
from src.core.interface import SimulationEngine

# Import Python engines (always available)
from src.engines.py_naive import PythonNaiveEngine
from src.engines.py_numpy import NumPyVectorizedEngine
from src.engines.py_nogil import PythonNogilEngine

# Try to import Cython engines (may not be available if not compiled)
CythonSerialEngine = None
CythonParallelEngine = None

try:
    from src.engines.cy_serial import CythonSerialEngine
except ImportError:
    pass

try:
    from src.engines.cy_parallel import CythonParallelEngine
except ImportError:
    pass


# Engine registry mapping names to classes
_ENGINE_REGISTRY: Dict[str, Type[SimulationEngine]] = {
    "py_naive": PythonNaiveEngine,
    "py_numpy": NumPyVectorizedEngine,
    "py_nogil": PythonNogilEngine,
}

# Add Cython engines if available
if CythonSerialEngine is not None:
    _ENGINE_REGISTRY["cy_serial"] = CythonSerialEngine

if CythonParallelEngine is not None:
    _ENGINE_REGISTRY["cy_parallel"] = CythonParallelEngine


def get_engine(name: str) -> SimulationEngine:
    """Get an engine instance by name.
    
    Args:
        name: Engine name (e.g., "py_naive", "cy_parallel")
        
    Returns:
        Instance of the requested engine
        
    Raises:
        ValueError: If engine name is unknown or unavailable
    """
    if name not in _ENGINE_REGISTRY:
        available = ", ".join(_ENGINE_REGISTRY.keys())
        raise ValueError(
            f"Unknown engine '{name}'. Available engines: {available}"
        )
    
    engine_class = _ENGINE_REGISTRY[name]
    return engine_class()


def list_available_engines() -> List[str]:
    """List all available engine names.
    
    Returns:
        List of available engine names
    """
    return list(_ENGINE_REGISTRY.keys())


def is_engine_available(name: str) -> bool:
    """Check if an engine is available.
    
    Args:
        name: Engine name to check
        
    Returns:
        True if engine is available, False otherwise
    """
    return name in _ENGINE_REGISTRY


def get_engine_info() -> Dict[str, Dict[str, str]]:
    """Get information about all available engines.
    
    Returns:
        Dictionary mapping engine names to their metadata
    """
    info = {}
    
    for name, engine_class in _ENGINE_REGISTRY.items():
        engine_info = {
            "class": engine_class.__name__,
            "module": engine_class.__module__,
        }
        
        # Add specific info based on engine type
        if name.startswith("py_"):
            engine_info["type"] = "Python"
        elif name.startswith("cy_"):
            engine_info["type"] = "Cython"
        
        if "parallel" in name or "nogil" in name:
            engine_info["parallel"] = "True"
        else:
            engine_info["parallel"] = "False"
        
        info[name] = engine_info
    
    return info
