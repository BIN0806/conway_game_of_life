"""System resource monitoring for benchmarking."""

import threading
import time
from typing import Dict, List, Optional
import psutil
import sys


class SystemMonitor:
    """Monitors CPU and memory usage during benchmarking."""
    
    def __init__(self, sample_interval: float = 0.1):
        """Initialize system monitor.
        
        Args:
            sample_interval: Time between samples in seconds
        """
        self._sample_interval = sample_interval
        self._monitoring = False
        self._monitor_thread: Optional[threading.Thread] = None
        self._cpu_samples: List[float] = []
        self._memory_samples: List[float] = []
        self._per_core_samples: List[List[float]] = []
        self._lock = threading.Lock()
    
    def start_monitoring(self) -> None:
        """Start background monitoring thread."""
        if self._monitoring:
            return
        
        self._monitoring = True
        self._cpu_samples = []
        self._memory_samples = []
        self._per_core_samples = []
        
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop,
            daemon=True
        )
        self._monitor_thread.start()
    
    def stop_monitoring(self) -> None:
        """Stop background monitoring thread."""
        self._monitoring = False
        if self._monitor_thread is not None:
            self._monitor_thread.join(timeout=1.0)
    
    def _monitor_loop(self) -> None:
        """Background monitoring loop."""
        while self._monitoring:
            # Sample CPU usage
            cpu_percent = psutil.cpu_percent(interval=None)
            memory_percent = psutil.virtual_memory().percent
            
            # Sample per-core CPU usage
            per_core = psutil.cpu_percent(percpu=True, interval=None)
            
            with self._lock:
                self._cpu_samples.append(cpu_percent)
                self._memory_samples.append(memory_percent)
                self._per_core_samples.append(per_core)
            
            time.sleep(self._sample_interval)
    
    def get_cpu_usage(self) -> Dict[str, float]:
        """Get current CPU usage statistics.
        
        Returns:
            Dictionary with CPU usage metrics
        """
        with self._lock:
            if not self._cpu_samples:
                return {"current": 0.0, "average": 0.0, "max": 0.0}
            
            return {
                "current": self._cpu_samples[-1] if self._cpu_samples else 0.0,
                "average": sum(self._cpu_samples) / len(self._cpu_samples),
                "max": max(self._cpu_samples),
            }
    
    def get_memory_usage(self) -> Dict[str, float]:
        """Get current memory usage statistics.
        
        Returns:
            Dictionary with memory usage metrics (percentages and bytes)
        """
        memory = psutil.virtual_memory()
        
        with self._lock:
            if not self._memory_samples:
                return {
                    "current_percent": memory.percent,
                    "average_percent": memory.percent,
                    "max_percent": memory.percent,
                    "total_bytes": memory.total,
                    "available_bytes": memory.available,
                    "used_bytes": memory.used,
                }
            
            return {
                "current_percent": memory.percent,
                "average_percent": sum(self._memory_samples) / len(self._memory_samples),
                "max_percent": max(self._memory_samples),
                "total_bytes": memory.total,
                "available_bytes": memory.available,
                "used_bytes": memory.used,
            }
    
    def get_per_core_usage(self) -> Dict[str, List[float]]:
        """Get per-core CPU usage statistics.
        
        Returns:
            Dictionary with per-core metrics
        """
        with self._lock:
            if not self._per_core_samples:
                num_cores = psutil.cpu_count()
                return {
                    "current": [0.0] * num_cores,
                    "average": [0.0] * num_cores,
                    "max": [0.0] * num_cores,
                }
            
            num_cores = len(self._per_core_samples[0])
            current = self._per_core_samples[-1] if self._per_core_samples else [0.0] * num_cores
            
            # Calculate averages and maxes per core
            averages = []
            maximums = []
            for core_idx in range(num_cores):
                core_values = [sample[core_idx] for sample in self._per_core_samples]
                averages.append(sum(core_values) / len(core_values))
                maximums.append(max(core_values))
            
            return {
                "current": current,
                "average": averages,
                "max": maximums,
            }
    
    def get_cpu_info(self) -> Dict[str, any]:
        """Get CPU hardware information.
        
        Returns:
            Dictionary with CPU information
        """
        cpu_count = psutil.cpu_count(logical=True)
        cpu_count_physical = psutil.cpu_count(logical=False)
        
        # Try to get CPU frequency
        try:
            cpu_freq = psutil.cpu_freq()
            freq_current = cpu_freq.current if cpu_freq else None
            freq_max = cpu_freq.max if cpu_freq else None
        except Exception:
            freq_current = None
            freq_max = None
        
        # Get CPU model/platform info
        platform_info = {
            "system": sys.platform,
            "processor": sys.platform,
            "python_version": sys.version.split()[0],
        }
        
        # Try to get more detailed CPU info (platform-specific)
        try:
            if sys.platform == "darwin":
                import platform
                platform_info["processor"] = platform.processor()
                platform_info["machine"] = platform.machine()
        except Exception:
            pass
        
        return {
            "logical_cores": cpu_count,
            "physical_cores": cpu_count_physical or cpu_count,
            "frequency_mhz": freq_current,
            "frequency_max_mhz": freq_max,
            "platform": platform_info,
        }
    
    def get_average_stats(self) -> Dict[str, any]:
        """Get average statistics over monitoring period.
        
        Returns:
            Dictionary with average CPU, memory, and per-core stats
        """
        return {
            "cpu": self.get_cpu_usage(),
            "memory": self.get_memory_usage(),
            "per_core": self.get_per_core_usage(),
            "cpu_info": self.get_cpu_info(),
        }
    
    def reset(self) -> None:
        """Reset all collected samples."""
        with self._lock:
            self._cpu_samples = []
            self._memory_samples = []
            self._per_core_samples = []
