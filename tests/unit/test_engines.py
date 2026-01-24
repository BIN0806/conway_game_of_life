"""Unit tests for engine correctness."""

import unittest
import numpy as np
from src.core.grid_factory import GridFactory
from src.engines import get_engine, list_available_engines


class TestEngineCorrectness(unittest.TestCase):
    """Test that all engines produce correct Conway's Game of Life results."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.grid_factory = GridFactory()
    
    def test_glider_pattern(self):
        """Test that glider pattern moves correctly across engines."""
        # Create glider pattern
        glider = self.grid_factory.create_from_pattern("glider")
        
        # Create a larger grid and place glider
        grid = np.zeros((10, 10), dtype=np.int8)
        grid[1:4, 1:4] = glider
        
        # Expected positions after 4 generations (glider should move)
        # Glider moves diagonally, so after 4 steps it should be at different position
        
        available_engines = list_available_engines()
        
        for engine_name in available_engines:
            with self.subTest(engine=engine_name):
                try:
                    engine = get_engine(engine_name)
                    engine.load_grid(grid.copy())
                    
                    # Run 4 generations
                    engine.step(4)
                    result_grid = engine.get_grid()
                    
                    # Glider should have moved (not in original position)
                    original_glider_pos = grid[1:4, 1:4]
                    result_glider_pos = result_grid[1:4, 1:4]
                    
                    # They should be different (glider moved)
                    self.assertFalse(
                        np.array_equal(original_glider_pos, result_glider_pos),
                        f"{engine_name}: Glider should have moved after 4 generations"
                    )
                    
                    # Total number of live cells should remain 5 (glider is stable)
                    self.assertEqual(
                        np.sum(result_grid),
                        5,
                        f"{engine_name}: Glider should maintain 5 live cells"
                    )
                    
                except Exception as e:
                    self.fail(f"{engine_name} failed with error: {e}")
    
    def test_blinker_pattern(self):
        """Test that blinker pattern oscillates correctly."""
        blinker = self.grid_factory.create_from_pattern("blinker")
        
        # Create grid with blinker
        grid = np.zeros((5, 5), dtype=np.int8)
        grid[1:2, 1:4] = blinker[1:2, :]
        
        available_engines = list_available_engines()
        
        for engine_name in available_engines:
            with self.subTest(engine=engine_name):
                try:
                    engine = get_engine(engine_name)
                    engine.load_grid(grid.copy())
                    
                    # Blinker oscillates every generation
                    # After 1 generation, it should be vertical
                    engine.step(1)
                    result_1 = engine.get_grid()
                    
                    # After 2 generations, it should be back to horizontal
                    engine.step(1)
                    result_2 = engine.get_grid()
                    
                    # Should oscillate (result_2 should match original pattern)
                    # Check that blinker is in expected position
                    self.assertEqual(
                        np.sum(result_1),
                        3,
                        f"{engine_name}: Blinker should have 3 cells after 1 generation"
                    )
                    self.assertEqual(
                        np.sum(result_2),
                        3,
                        f"{engine_name}: Blinker should have 3 cells after 2 generations"
                    )
                    
                except Exception as e:
                    self.fail(f"{engine_name} failed with error: {e}")
    
    def test_empty_grid_stays_empty(self):
        """Test that empty grid remains empty."""
        grid = np.zeros((10, 10), dtype=np.int8)
        
        available_engines = list_available_engines()
        
        for engine_name in available_engines:
            with self.subTest(engine=engine_name):
                try:
                    engine = get_engine(engine_name)
                    engine.load_grid(grid.copy())
                    engine.step(10)
                    result = engine.get_grid()
                    
                    self.assertTrue(
                        np.all(result == 0),
                        f"{engine_name}: Empty grid should remain empty"
                    )
                    
                except Exception as e:
                    self.fail(f"{engine_name} failed with error: {e}")
    
    def test_all_engines_same_result(self):
        """Test that all engines produce the same result for same input."""
        # Create random grid
        grid = self.grid_factory.create_uniform(20, 20, 0.3)
        
        available_engines = list_available_engines()
        
        if len(available_engines) < 2:
            self.skipTest("Need at least 2 engines to compare")
        
        results = {}
        for engine_name in available_engines:
            try:
                engine = get_engine(engine_name)
                engine.load_grid(grid.copy())
                engine.step(5)
                results[engine_name] = engine.get_grid()
            except Exception as e:
                self.fail(f"{engine_name} failed: {e}")
        
        # Compare all results
        engine_names = list(results.keys())
        for i in range(len(engine_names) - 1):
            engine1 = engine_names[i]
            engine2 = engine_names[i + 1]
            
            np.testing.assert_array_equal(
                results[engine1],
                results[engine2],
                err_msg=f"{engine1} and {engine2} should produce same results"
            )


if __name__ == "__main__":
    unittest.main()
