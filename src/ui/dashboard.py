"""Streamlit dashboard for Conway's Game of Life benchmarking."""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import streamlit as st
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any, List, Optional
import time

from src.core.config_loader import ConfigLoader
from src.core.grid_factory import GridFactory
from src.engines import get_engine, list_available_engines, is_engine_available
from src.monitoring.metrics import MetricCollector
from src.monitoring.system_monitor import SystemMonitor
from src.monitoring.report_generator import ReportGenerator


# Page configuration
st.set_page_config(
    page_title="Conway's Game of Life HPC Benchmark",
    layout="wide"
)


def load_json_report(file_path: str) -> Optional[Dict[str, Any]]:
    """Load JSON report file.
    
    Args:
        file_path: Path to JSON report file
        
    Returns:
        Report dictionary or None if error
    """
    try:
        with open(file_path, 'r') as f:
            return json.load(f)
    except Exception as e:
        st.error(f"Error loading report: {e}")
        return None


def list_report_files(directory: str = "data/reports") -> List[str]:
    """List all JSON report files.
    
    Args:
        directory: Directory to search
        
    Returns:
        List of report file paths
    """
    report_dir = Path(directory)
    if not report_dir.exists():
        return []
    
    return sorted(
        [str(f) for f in report_dir.glob("*.json")],
        reverse=True
    )


def visualize_grid(grid: np.ndarray, title: str = "Grid State"):
    """Visualize grid as heatmap.
    
    Args:
        grid: 2D NumPy array
        title: Plot title
    """
    fig = px.imshow(
        grid,
        color_continuous_scale="Viridis",
        title=title,
        aspect="equal"
    )
    fig.update_layout(
        xaxis_title="X",
        yaxis_title="Y",
        coloraxis_colorbar_title="State"
    )
    st.plotly_chart(fig, use_container_width=True)


def page_run_benchmark():
    """Run Benchmark page."""
    st.header("Run Benchmark")
    
    # Configuration form
    with st.form("benchmark_config"):
        col1, col2 = st.columns(2)
        
        with col1:
            grid_width = st.number_input("Grid Width", min_value=64, max_value=10000, value=512, step=64)
            grid_height = st.number_input("Grid Height", min_value=64, max_value=10000, value=512, step=64)
            generations = st.number_input("Generations", min_value=1, max_value=10000, value=100, step=10)
        
        with col2:
            distribution = st.selectbox(
                "Initial Distribution",
                ["uniform", "gaussian"],
                index=0
            )
            
            if distribution == "uniform":
                density = st.slider("Density", 0.0, 1.0, 0.3, 0.05)
                dist_params = {"density": density}
            else:
                center_x = st.number_input("Center X", value=grid_width // 2)
                center_y = st.number_input("Center Y", value=grid_height // 2)
                std = st.number_input("Standard Deviation", min_value=1.0, value=100.0)
                dist_params = {"center": [center_x, center_y], "std": std}
        
        # Engine selection
        available_engines = list_available_engines()
        selected_engines = st.multiselect(
            "Engines to Run",
            available_engines,
            default=available_engines[:2] if len(available_engines) >= 2 else available_engines
        )
        
        submitted = st.form_submit_button("Run Benchmark", type="primary")
    
    if submitted and selected_engines:
        # Create configuration
        config = {
            "grid": {
                "width": grid_width,
                "height": grid_height,
                "initial_distribution": distribution,
                "distribution_params": dist_params
            },
            "simulation": {
                "generations": generations,
                "headless": False
            },
            "engines": selected_engines,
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
        
        # Create grid
        grid_factory = GridFactory()
        if distribution == "uniform":
            grid = grid_factory.create_uniform(grid_width, grid_height, dist_params["density"])
        else:
            grid = grid_factory.create_gaussian(
                grid_width,
                grid_height,
                tuple(dist_params["center"]),
                dist_params["std"]
            )
        
        # Initialize monitoring
        system_monitor = SystemMonitor()
        system_monitor.start_monitoring()
        
        # Run benchmarks
        results = []
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for idx, engine_name in enumerate(selected_engines):
            status_text.text(f"Running {engine_name}...")
            
            try:
                engine = get_engine(engine_name)
                engine.load_grid(grid.copy())
                
                start_time = time.perf_counter()
                elapsed = engine.step(generations)
                end_time = time.perf_counter()
                
                mcups = MetricCollector.calculate_mcups(
                    grid_width,
                    grid_height,
                    generations,
                    elapsed
                )
                
                results.append({
                    "engine": engine_name,
                    "mcups": mcups,
                    "total_time": elapsed,
                    "status": "completed"
                })
                
            except Exception as e:
                st.error(f"Error running {engine_name}: {e}")
                results.append({
                    "engine": engine_name,
                    "mcups": 0.0,
                    "total_time": 0.0,
                    "status": "error"
                })
            
            progress_bar.progress((idx + 1) / len(selected_engines))
        
        system_monitor.stop_monitoring()
        status_text.text("Benchmark complete!")
        
        # Display results
        st.subheader("Results")
        
        # Results table
        df_results = pd.DataFrame(results)
        st.dataframe(df_results[["engine", "mcups", "total_time"]], use_container_width=True)
        
        # Performance chart
        fig = px.bar(
            df_results,
            x="engine",
            y="mcups",
            title="MCUPS by Engine",
            labels={"mcups": "MCUPS", "engine": "Engine"}
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # System stats
        system_stats = system_monitor.get_average_stats()
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Avg CPU Usage", f"{system_stats['cpu']['average']:.1f}%")
        with col2:
            st.metric("Peak Memory", f"{system_stats['memory']['max_percent']:.1f}%")
        with col3:
            st.metric("Cores", system_stats['cpu_info']['logical_cores'])
        
        # Save report
        report_gen = ReportGenerator()
        json_path = report_gen.generate_json_report(
            config,
            results,
            system_stats,
            system_monitor.get_cpu_info()
        )
        st.success(f"Report saved to: {json_path}")


def page_results_view():
    """Results View page."""
    st.header("View Results")
    
    # Load report
    report_files = list_report_files()
    
    if not report_files:
        st.warning("No reports found in data/reports/")
        return
    
    selected_report = st.selectbox("Select Report", report_files)
    
    if selected_report:
        report = load_json_report(selected_report)
        
        if report:
            # Display metadata
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Grid Size", f"{report['config']['width']}x{report['config']['height']}")
            with col2:
                st.metric("Generations", report['config']['generations'])
            with col3:
                st.metric("Timestamp", report['timestamp'])
            
            # Results table
            st.subheader("Performance Results")
            df_results = pd.DataFrame(report['results'])
            st.dataframe(df_results, use_container_width=True)
            
            # Performance comparison chart
            fig = px.bar(
                df_results,
                x="engine",
                y="mcups",
                title="MCUPS by Engine",
                labels={"mcups": "MCUPS", "engine": "Engine"}
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Speedup chart
            if "speedup" in df_results.columns:
                fig = px.bar(
                    df_results,
                    x="engine",
                    y="speedup",
                    title="Speedup vs Baseline",
                    labels={"speedup": "Speedup", "engine": "Engine"}
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # System stats
            if "system_stats" in report:
                st.subheader("System Statistics")
                stats = report["system_stats"]
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Avg CPU", f"{stats.get('avg_cpu', 0):.1f}%")
                with col2:
                    st.metric("Peak Memory", f"{stats.get('peak_memory_percent', 0):.1f}%")


def page_performance_comparison():
    """Performance Comparison page."""
    st.header("Performance Comparison")
    
    # Load multiple reports
    report_files = list_report_files()
    
    if not report_files:
        st.warning("No reports found. Run benchmarks first.")
        return
    
    selected_reports = st.multiselect(
        "Select Reports to Compare",
        report_files,
        default=report_files[:5] if len(report_files) >= 5 else report_files
    )
    
    if selected_reports:
        # Aggregate data
        all_results = []
        for report_path in selected_reports:
            report = load_json_report(report_path)
            if report:
                grid_size = report['config']['width'] * report['config']['height']
                for result in report['results']:
                    all_results.append({
                        "grid_size": grid_size,
                        "engine": result['engine'],
                        "mcups": result['mcups'],
                        "time_per_step": result['total_time'] / report['config']['generations']
                    })
        
        if all_results:
            df = pd.DataFrame(all_results)
            
            # Line chart: Grid Size vs Time per Step
            fig = px.line(
                df,
                x="grid_size",
                y="time_per_step",
                color="engine",
                title="Grid Size vs Time per Step",
                labels={"grid_size": "Grid Size (cells)", "time_per_step": "Time per Step (seconds)"}
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Line chart: Grid Size vs MCUPS
            fig = px.line(
                df,
                x="grid_size",
                y="mcups",
                color="engine",
                title="Grid Size vs MCUPS",
                labels={"grid_size": "Grid Size (cells)", "mcups": "MCUPS"}
            )
            st.plotly_chart(fig, use_container_width=True)


def page_core_utilization():
    """Core Utilization page."""
    st.header("CPU Core Utilization")
    
    # This would require real-time monitoring data
    # For now, show a placeholder
    st.info("Core utilization data is collected during benchmark runs and saved in reports.")
    
    report_files = list_report_files()
    if report_files:
        selected_report = st.selectbox("Select Report", report_files)
        report = load_json_report(selected_report)
        
        if report and "system_stats" in report:
            # Show CPU info
            hardware = report.get("hardware", {})
            st.metric("Logical Cores", hardware.get("logical_cores", "N/A"))
            st.metric("Physical Cores", hardware.get("physical_cores", "N/A"))


def page_grid_visualization():
    """Grid Visualization page."""
    st.header("Grid Visualization")
    
    # Simple grid generator for demo
    col1, col2 = st.columns(2)
    
    with col1:
        grid_width = st.number_input("Width", min_value=32, max_value=1024, value=256, step=32)
        grid_height = st.number_input("Height", min_value=32, max_value=1024, value=256, step=32)
        pattern = st.selectbox("Pattern", ["glider", "blinker", "beacon", "pulsar", "random"])
    
    with col2:
        if pattern == "random":
            density = st.slider("Density", 0.0, 1.0, 0.3, 0.05)
        else:
            density = None
    
    if st.button("Generate Grid"):
        grid_factory = GridFactory()
        
        if pattern == "random":
            grid = grid_factory.create_uniform(grid_width, grid_height, density)
        else:
            small_grid = grid_factory.create_from_pattern(pattern)
            # Center it in a larger grid
            grid = np.zeros((grid_height, grid_width), dtype=np.int8)
            start_y = (grid_height - small_grid.shape[0]) // 2
            start_x = (grid_width - small_grid.shape[1]) // 2
            grid[start_y:start_y+small_grid.shape[0], start_x:start_x+small_grid.shape[1]] = small_grid
        
        visualize_grid(grid, f"Pattern: {pattern}")


def main():
    """Main dashboard application."""
    st.title("Conway's Game of Life HPC Benchmark Suite")
    
    # Sidebar navigation
    page = st.sidebar.selectbox(
        "Navigation",
        [
            "Run Benchmark",
            "View Results",
            "Performance Comparison",
            "Core Utilization",
            "Grid Visualization"
        ]
    )
    
    # Route to appropriate page
    if page == "Run Benchmark":
        page_run_benchmark()
    elif page == "View Results":
        page_results_view()
    elif page == "Performance Comparison":
        page_performance_comparison()
    elif page == "Core Utilization":
        page_core_utilization()
    elif page == "Grid Visualization":
        page_grid_visualization()


if __name__ == "__main__":
    main()
