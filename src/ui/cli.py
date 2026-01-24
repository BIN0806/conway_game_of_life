"""Rich-based CLI interface for Conway's Game of Life benchmarking."""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import argparse
import time
from typing import List, Dict, Any, Optional
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
from rich.live import Live
from rich.layout import Layout
from rich.text import Text
import numpy as np

from src.core.config_loader import ConfigLoader
from src.core.grid_factory import GridFactory
from src.engines import get_engine, list_available_engines, is_engine_available
from src.monitoring.metrics import MetricCollector
from src.monitoring.system_monitor import SystemMonitor
from src.monitoring.report_generator import ReportGenerator


console = Console()


def get_gil_status() -> str:
    """Get GIL status information.
    
    Returns:
        String describing GIL status
    """
    import sys
    if sys.version_info >= (3, 13):
        # Python 3.13+ may have free-threading
        return "Free-threading (3.13+)"
    else:
        return "GIL-enabled"


def create_header_panel(system_monitor: SystemMonitor) -> Panel:
    """Create header panel with system information.
    
    Args:
        system_monitor: SystemMonitor instance
        
    Returns:
        Rich Panel with system info
    """
    cpu_info = system_monitor.get_cpu_info()
    python_version = sys.version.split()[0]
    gil_status = get_gil_status()
    
    info_text = f"""
[bold cyan]CPU:[/bold cyan] {cpu_info.get('platform', {}).get('processor', 'Unknown')}
[bold cyan]Cores:[/bold cyan] {cpu_info.get('logical_cores', 'Unknown')} logical, {cpu_info.get('physical_cores', 'Unknown')} physical
[bold cyan]Python:[/bold cyan] {python_version}
[bold cyan]GIL Status:[/bold cyan] {gil_status}
    """.strip()
    
    return Panel(info_text, title="[bold green]System Information[/bold green]", border_style="green")


def create_results_table(results: List[Dict[str, Any]]) -> Table:
    """Create results comparison table.
    
    Args:
        results: List of result dictionaries
        
    Returns:
        Rich Table with results
    """
    table = Table(title="[bold cyan]Engine Performance Comparison[/bold cyan]")
    table.add_column("Engine", style="cyan", no_wrap=True)
    table.add_column("MCUPS", style="magenta", justify="right")
    table.add_column("Time", style="yellow", justify="right")
    table.add_column("Speedup", style="green", justify="right")
    table.add_column("Status", style="bright_black")
    
    # Find baseline (py_naive) for speedup calculation
    baseline_time = None
    for result in results:
        if result.get("engine") == "py_naive":
            baseline_time = result.get("total_time")
            break
    
    for result in results:
        engine = result.get("engine", "unknown")
        mcups = result.get("mcups", 0.0)
        total_time = result.get("total_time", 0.0)
        status = result.get("status", "completed")
        
        # Calculate speedup relative to baseline
        if baseline_time and baseline_time > 0:
            speedup = baseline_time / total_time if total_time > 0 else 0.0
        else:
            speedup = 1.0
        
        # Format status with color
        if status == "completed":
            status_text = Text("✓", style="green")
        elif status == "running":
            status_text = Text("⟳", style="yellow")
        elif status == "error":
            status_text = Text("✗", style="red")
        else:
            status_text = Text("○", style="bright_black")
        
        table.add_row(
            engine,
            MetricCollector.format_mcups(mcups),
            MetricCollector.format_time(total_time),
            MetricCollector.format_speedup(speedup),
            status_text
        )
    
    return table


def run_benchmark(config_path: str, engines: Optional[List[str]] = None) -> None:
    """Run benchmark with specified configuration.
    
    Args:
        config_path: Path to configuration YAML file
        engines: Optional list of engine names to run (default: all from config)
    """
    # Load configuration
    try:
        config = ConfigLoader.load_config(config_path)
    except Exception as e:
        console.print(f"[red]Error loading configuration:[/red] {e}")
        sys.exit(1)
    
    # Get engines to run
    if engines is None:
        engines = config.get("engines", list_available_engines())
    
    # Filter to only available engines
    available_engines = [e for e in engines if is_engine_available(e)]
    if not available_engines:
        console.print("[red]No available engines to run![/red]")
        sys.exit(1)
    
    # Initialize monitoring
    system_monitor = SystemMonitor(
        sample_interval=config.get("monitoring", {}).get("sample_interval", 0.1)
    )
    
    # Create grid
    grid_config = config["grid"]
    grid_factory = GridFactory()
    
    if grid_config["initial_distribution"] == "uniform":
        density = grid_config.get("distribution_params", {}).get("density", 0.3)
        grid = grid_factory.create_uniform(
            grid_config["width"],
            grid_config["height"],
            density
        )
    elif grid_config["initial_distribution"] == "gaussian":
        center = grid_config.get("distribution_params", {}).get("center", [0, 0])
        std = grid_config.get("distribution_params", {}).get("std", 100.0)
        grid = grid_factory.create_gaussian(
            grid_config["width"],
            grid_config["height"],
            tuple(center),
            std
        )
    else:
        console.print(f"[red]Unknown distribution: {grid_config['initial_distribution']}[/red]")
        sys.exit(1)
    
    generations = config["simulation"]["generations"]
    grid_size = grid_config["width"] * grid_config["height"]
    
    # Initialize results
    results: List[Dict[str, Any]] = []
    
    # Create layout
    layout = Layout()
    layout.split_column(
        Layout(name="header", size=7),
        Layout(name="body"),
        Layout(name="footer", size=3)
    )
    
    # Start monitoring
    if config.get("monitoring", {}).get("collect_system_stats", True):
        system_monitor.start_monitoring()
    
    # Run benchmarks
    with Live(layout, refresh_per_second=4, screen=True) as live:
        # Update header
        layout["header"].update(create_header_panel(system_monitor))
        
        # Run each engine
        for engine_name in available_engines:
            try:
                # Update status
                results.append({
                    "engine": engine_name,
                    "status": "running",
                    "mcups": 0.0,
                    "total_time": 0.0
                })
                
                # Create engine
                engine = get_engine(engine_name)
                engine.load_grid(grid.copy())
                
                # Run simulation with progress
                with Progress(
                    SpinnerColumn(),
                    TextColumn("[progress.description]{task.description}"),
                    BarColumn(),
                    TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                    TimeElapsedColumn(),
                    console=console
                ) as progress:
                    task = progress.add_task(f"[cyan]Running {engine_name}...", total=generations)
                    
                    start_time = time.perf_counter()
                    elapsed = engine.step(generations)
                    end_time = time.perf_counter()
                
                # Calculate metrics
                mcups = MetricCollector.calculate_mcups(
                    grid_config["width"],
                    grid_config["height"],
                    generations,
                    elapsed
                )
                
                # Update results
                for result in results:
                    if result["engine"] == engine_name:
                        result["status"] = "completed"
                        result["mcups"] = mcups
                        result["total_time"] = elapsed
                        break
                
            except Exception as e:
                console.print(f"[red]Error running {engine_name}:[/red] {e}")
                for result in results:
                    if result["engine"] == engine_name:
                        result["status"] = "error"
                        break
            
            # Update display
            layout["body"].update(create_results_table(results))
            
            # Update footer with current best
            best_mcups = max((r.get("mcups", 0.0) for r in results if r.get("status") == "completed"), default=0.0)
            footer_text = f"[bold green]Best:[/bold green] {MetricCollector.format_mcups(best_mcups)}"
            layout["footer"].update(Panel(footer_text, border_style="green"))
        
        # Stop monitoring
        system_monitor.stop_monitoring()
    
    # Generate reports
    if config.get("output", {}).get("generate_json_report", True):
        report_gen = ReportGenerator(
            output_directory=config.get("output", {}).get("report_directory", "data/reports")
        )
        
        system_stats = system_monitor.get_average_stats() if config.get("monitoring", {}).get("collect_system_stats", True) else None
        hardware_info = system_monitor.get_cpu_info()
        
        json_path = report_gen.generate_json_report(
            config,
            results,
            system_stats,
            hardware_info
        )
        console.print(f"[green]JSON report saved to:[/green] {json_path}")
        
        if config.get("output", {}).get("generate_html_report", False):
            html_path = report_gen.generate_html_report(json_path)
            console.print(f"[green]HTML report saved to:[/green] {html_path}")
    
    # Final summary
    console.print("\n[bold cyan]Benchmark Complete![/bold cyan]")
    console.print(create_results_table(results))


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Conway's Game of Life HPC Benchmarking Suite"
    )
    parser.add_argument(
        "--mode",
        choices=["benchmark", "demo"],
        default="benchmark",
        help="Run mode: benchmark or demo"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default_bench.yaml",
        help="Path to configuration YAML file"
    )
    parser.add_argument(
        "--engines",
        type=str,
        help="Comma-separated list of engines to run (e.g., 'py_naive,cy_parallel')"
    )
    
    args = parser.parse_args()
    
    # Determine config path based on mode
    if args.mode == "demo":
        config_path = "configs/visual_demo.yaml"
    else:
        config_path = args.config
    
    # Parse engines
    engines = None
    if args.engines:
        engines = [e.strip() for e in args.engines.split(",")]
    
    # Run benchmark
    run_benchmark(config_path, engines)


if __name__ == "__main__":
    main()
