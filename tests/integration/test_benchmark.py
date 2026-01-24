"""Integration tests for end-to-end benchmarking."""

import unittest
import tempfile
import os
from pathlib import Path
from src.core.config_loader import ConfigLoader
from src.core.grid_factory import GridFactory
from src.engines import get_engine, list_available_engines
from src.monitoring.metrics import MetricCollector
from src.monitoring.system_monitor import SystemMonitor
from src.monitoring.report_generator import ReportGenerator


class TestBenchmarkIntegration(unittest.TestCase):
    """Integration tests for complete benchmarking workflow."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.grid_factory = GridFactory()
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_single_engine_benchmark(self):
        """Test running a benchmark with a single engine."""
        available_engines = list_available_engines()
        if not available_engines:
            self.skipTest("No engines available")
        
        engine_name = available_engines[0]
        engine = get_engine(engine_name)
        
        # Create small grid
        grid = self.grid_factory.create_uniform(64, 64, 0.3)
        engine.load_grid(grid)
        
        # Run simulation
        elapsed = engine.step(10)
        
        # Verify results
        self.assertGreater(elapsed, 0, "Elapsed time should be positive")
        result_grid = engine.get_grid()
        self.assertEqual(result_grid.shape, grid.shape, "Grid shape should be preserved")
    
    def test_multiple_engines_benchmark(self):
        """Test running benchmarks with multiple engines."""
        available_engines = list_available_engines()
        if len(available_engines) < 2:
            self.skipTest("Need at least 2 engines")
        
        grid = self.grid_factory.create_uniform(128, 128, 0.3)
        results = []
        
        for engine_name in available_engines[:2]:  # Test first 2 engines
            engine = get_engine(engine_name)
            engine.load_grid(grid.copy())
            elapsed = engine.step(10)
            
            mcups = MetricCollector.calculate_mcups(128, 128, 10, elapsed)
            
            results.append({
                "engine": engine_name,
                "mcups": mcups,
                "total_time": elapsed
            })
        
        # Verify results
        self.assertEqual(len(results), 2, "Should have 2 results")
        for result in results:
            self.assertGreater(result["mcups"], 0, "MCUPS should be positive")
            self.assertGreater(result["total_time"], 0, "Time should be positive")
    
    def test_system_monitoring(self):
        """Test system monitoring during benchmark."""
        monitor = SystemMonitor(sample_interval=0.1)
        monitor.start_monitoring()
        
        # Simulate some work
        import time
        time.sleep(0.5)
        
        monitor.stop_monitoring()
        
        # Check that samples were collected
        cpu_usage = monitor.get_cpu_usage()
        memory_usage = monitor.get_memory_usage()
        
        self.assertIn("average", cpu_usage, "CPU usage should have average")
        self.assertIn("average_percent", memory_usage, "Memory usage should have average")
    
    def test_report_generation(self):
        """Test JSON report generation."""
        report_gen = ReportGenerator(output_directory=self.temp_dir)
        
        config = {
            "grid": {
                "width": 256,
                "height": 256,
                "initial_distribution": "uniform",
                "distribution_params": {"density": 0.3}
            },
            "simulation": {
                "generations": 10
            }
        }
        
        results = [
            {
                "engine": "py_naive",
                "mcups": 1.5,
                "total_time": 0.5
            }
        ]
        
        monitor = SystemMonitor()
        hardware_info = monitor.get_cpu_info()
        
        json_path = report_gen.generate_json_report(
            config,
            results,
            None,
            hardware_info
        )
        
        # Verify file was created
        self.assertTrue(os.path.exists(json_path), "JSON report should be created")
        
        # Verify file content
        import json
        with open(json_path, 'r') as f:
            report = json.load(f)
        
        self.assertIn("timestamp", report, "Report should have timestamp")
        self.assertIn("hardware", report, "Report should have hardware info")
        self.assertIn("results", report, "Report should have results")
        self.assertEqual(len(report["results"]), 1, "Report should have 1 result")


if __name__ == "__main__":
    unittest.main()
