# Conway's Game of Life Benchmarking Suite

A benchmarking suite for Conway's Game of Life, designed to empirically demonstrate performance differences between Python, Vectorized NumPy, Serial Cython, and OpenMP Parallelism in a "Free-Threaded" (Python 3.13t) environment.

## Architecture

This project implements a modular monolith with swappable engine cores, enabling empirical performance comparison across different optimization strategies. The system follows a clean separation between computation engines, monitoring, and visualization layers.

### Engine Implementations

1. **Python Naive** (`py_naive`): Baseline pure Python implementation with double loops. No optimizations - serves as reference for performance comparison.

2. **NumPy Vectorized** (`py_numpy`): Leverages NumPy's vectorized operations and SIMD instructions through convolution operations. Single-threaded but significantly faster than naive Python.

3. **Cython Serial** (`cy_serial`): Compiled Cython with direct memory access, ghost cell padding, and GIL release. Optimized for single-threaded performance.

4. **Cython Parallel** (`cy_parallel`): The "Ferrari" engine - OpenMP parallelization with static scheduling, double buffering, and ghost cells. Targets >500 MCUPS on consumer hardware.

5. **Python 3.13t Free-Threading** (`py_nogil`): Experimental engine using Python 3.13's free-threading capabilities with manual thread pool management. Demonstrates GIL-free Python performance.

## Features

- **5 Engine Implementations**: Python naive, NumPy vectorized, Cython serial, Cython parallel (OpenMP), Python 3.13t free-threading
- **Real-time Monitoring**: CPU core utilization, memory bandwidth, MCUPS (Million Cell Updates Per Second)
- **Dual Interfaces**: Rich-based CLI for development and Streamlit dashboard for analysis
- **Comprehensive Reporting**: JSON/HTML reports with hardware and performance metrics


## Build Instructions

### Prerequisites

- Python 3.13+ (with free-threading support for `py_nogil` engine)
- Cython 3.0+
- NumPy 1.24+
- OpenMP-compatible compiler (GCC, Clang, or MSVC)

### Installation

**Step 1: Create and activate a virtual environment (recommended)**

```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate
```

**Step 2: Install dependencies**

```bash
# Upgrade pip, setuptools, and wheel
pip install --upgrade pip setuptools wheel

# Install project dependencies
pip install -r requirements.txt
```

**Step 3: Build Cython extensions**

```bash
# Build Cython extensions (make sure virtual environment is activated)
python setup.py build_ext --inplace
```

**Note**: If you encounter "externally-managed-environment" errors, always use a virtual environment as shown above.

### Platform-Specific Notes

**macOS (Clang)**:
```bash
# Ensure OpenMP is available
brew install libomp
export CC=clang
export CFLAGS="-I$(brew --prefix libomp)/include"
export LDFLAGS="-L$(brew --prefix libomp)/lib -lomp"
python setup.py build_ext --inplace
```

**Linux (GCC)**:
```bash
# OpenMP typically included with GCC
python setup.py build_ext --inplace
```

**Windows (MSVC)**:
```bash
# OpenMP support built into MSVC
python setup.py build_ext --inplace
```

## Usage

### CLI Interface

The Rich-based CLI provides real-time feedback during benchmarking:

```bash
# Run benchmark with default configuration
python -m src.ui.cli --mode=benchmark --config=configs/default_bench.yaml

# Run visual demonstration (smaller grid for UI)
python -m src.ui.cli --mode=demo

# Run specific engines only
python -m src.ui.cli --engines=cy_parallel,py_numpy

# Custom configuration
python -m src.ui.cli --config=path/to/custom.yaml
```

The CLI displays:
- System information (CPU, cores, Python version, GIL status)
- Live performance comparison table
- Progress bars for each engine
- Real-time MCUPS metrics

### Streamlit Dashboard

Interactive web dashboard for analysis and visualization:

```bash
# Make sure you're in the project root directory
cd /path/to/conway_game_of_life

# Activate virtual environment
source venv/bin/activate

# Run Streamlit
streamlit run src/ui/dashboard.py
```

**Note**: The dashboard automatically adds the project root to Python's path, so it can be run from any location as long as you specify the full path to `dashboard.py`.

Features:
- **Run Benchmark**: Interactive form to configure and run benchmarks
- **View Results**: Load and visualize JSON reports
- **Performance Comparison**: Compare multiple benchmarks across grid sizes
- **Core Utilization**: View CPU core load distribution
- **Grid Visualization**: Visualize patterns and grid states

### Configuration Files

Configuration files use YAML format. Example:

```yaml
grid:
  width: 4096
  height: 4096
  initial_distribution: "gaussian"
  distribution_params:
    center: [2048, 2048]
    std: 512.0

simulation:
  generations: 1000
  headless: true

engines:
  - "py_naive"
  - "py_numpy"
  - "cy_serial"
  - "cy_parallel"
  - "py_nogil"

monitoring:
  collect_system_stats: true
  sample_interval: 0.1

output:
  generate_json_report: true
  generate_html_report: false
  report_directory: "data/reports"
```

### Python API

You can also use the engines programmatically:

```python
from src.engines import get_engine
from src.core.grid_factory import GridFactory
from src.monitoring.metrics import MetricCollector

# Create grid
factory = GridFactory()
grid = factory.create_uniform(512, 512, 0.3)

# Get engine
engine = get_engine("cy_parallel")
engine.load_grid(grid)

# Run simulation
elapsed = engine.step(1000)

# Calculate metrics
mcups = MetricCollector.calculate_mcups(512, 512, 1000, elapsed)
print(f"Performance: {MetricCollector.format_mcups(mcups)}")
```

## Testing

Run the test suite to verify engine correctness:

```bash
# Run all tests
python -m pytest tests/

# Run unit tests only
python -m pytest tests/unit/

# Run integration tests only
python -m pytest tests/integration/

# Run with verbose output
python -m pytest tests/ -v
```

Tests verify:
- Engine correctness (glider pattern movement, blinker oscillation)
- All engines produce identical results for same input
- Empty grids remain empty
- Integration with monitoring and reporting systems

## Performance Optimization Techniques

This project demonstrates several HPC optimization strategies:

1. **Ghost Cell Padding**: Eliminates boundary checks in hot loops by padding grids with zero borders
2. **Double Buffering**: Prevents race conditions in parallel implementations
3. **SIMD Vectorization**: Leverages NumPy's vectorized operations for parallel computation
4. **OpenMP Parallelization**: Static scheduling with `prange` for predictable performance
5. **GIL Release**: Cython engines release the Global Interpreter Lock for pure computation
6. **Memory Alignment**: Optimized memory access patterns for cache efficiency

## Project Structure

```
conway-life-bench/
├── configs/                    # YAML configuration files
│   ├── default_bench.yaml     # Standard hardware stress test
│   └── visual_demo.yaml       # UI demonstration config
├── data/
│   └── reports/               # Generated benchmark reports (JSON/HTML)
├── src/
│   ├── core/                  # Core interfaces and utilities
│   │   ├── interface.py      # SimulationEngine ABC
│   │   ├── grid_factory.py   # Grid generation utilities
│   │   └── config_loader.py   # Configuration loading/validation
│   ├── engines/               # 5 engine implementations
│   │   ├── py_naive.py        # Baseline Python
│   │   ├── py_numpy.py        # NumPy vectorized
│   │   ├── cy_serial.pyx     # Cython serial
│   │   ├── cy_parallel.pyx    # Cython parallel (OpenMP)
│   │   └── py_nogil.py        # Python 3.13t free-threading
│   ├── monitoring/            # Performance monitoring
│   │   ├── metrics.py         # MCUPS calculation
│   │   ├── system_monitor.py  # CPU/RAM tracking
│   │   └── report_generator.py # Report generation
│   └── ui/                    # User interfaces
│       ├── cli.py             # Rich-based CLI
│       └── dashboard.py       # Streamlit dashboard
├── tests/
│   ├── unit/                  # Unit tests
│   │   └── test_engines.py   # Engine correctness tests
│   └── integration/           # Integration tests
│       └── test_benchmark.py  # End-to-end tests
├── setup.py                   # Cython build configuration
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Troubleshooting

### Cython engines not compiling

**macOS**: Ensure OpenMP is installed:
```bash
brew install libomp
export CC=clang
export CFLAGS="-I$(brew --prefix libomp)/include"
export LDFLAGS="-L$(brew --prefix libomp)/lib -lomp"
```

**Linux**: OpenMP should be included with GCC. If not:
```bash
sudo apt-get install libomp-dev  # Ubuntu/Debian
```

**Windows**: OpenMP is built into MSVC. Ensure you're using the correct compiler.

### Python 3.13t free-threading not available

The `py_nogil` engine requires Python 3.13+ with free-threading enabled. If unavailable, the engine will still work but with a warning about GIL limitations.

### Out of Memory errors

Reduce grid size in configuration. Maximum recommended:
- 10k x 10k for most systems
- 30k x 30k maximum (enforced by config validation)

## Contributing

This project serves as a demonstration of HPC optimization techniques. Contributions welcome for:
- Additional engine implementations
- Performance optimizations
- Visualization improvements
- Documentation enhancements

## License

MIT
