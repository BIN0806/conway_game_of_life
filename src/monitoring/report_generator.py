"""Report generation for benchmark results."""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional
from src.monitoring.system_monitor import SystemMonitor
from src.monitoring.metrics import MetricCollector


class ReportGenerator:
    """Generates JSON and HTML reports from benchmark results."""
    
    def __init__(self, output_directory: str = "data/reports"):
        """Initialize report generator.
        
        Args:
            output_directory: Directory to save reports
        """
        self._output_directory = Path(output_directory)
        self._output_directory.mkdir(parents=True, exist_ok=True)
    
    def generate_json_report(
        self,
        config: Dict[str, Any],
        results: List[Dict[str, Any]],
        system_stats: Optional[Dict[str, Any]] = None,
        hardware_info: Optional[Dict[str, Any]] = None
    ) -> str:
        """Generate JSON benchmark report.
        
        Args:
            config: Configuration used for benchmark
            results: List of engine results with keys: engine, m cups, total_time, speedup
            system_stats: System statistics from monitoring
            hardware_info: Hardware information
            
        Returns:
            Path to generated JSON report file
        """
        # Get hardware info if not provided
        if hardware_info is None:
            monitor = SystemMonitor()
            hardware_info = monitor.get_cpu_info()
        
        # Create report structure
        report = {
            "timestamp": datetime.now().isoformat(),
            "hardware": hardware_info,
            "config": {
                "width": config["grid"]["width"],
                "height": config["grid"]["height"],
                "generations": config["simulation"]["generations"],
                "distribution": config["grid"]["initial_distribution"],
            },
            "results": results,
        }
        
        if system_stats:
            report["system_stats"] = {
                "avg_cpu": system_stats.get("cpu", {}).get("average", 0.0),
                "peak_memory_percent": system_stats.get("memory", {}).get("max_percent", 0.0),
                "peak_memory_bytes": system_stats.get("memory", {}).get("used_bytes", 0),
            }
        
        # Generate filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"bench_{timestamp}.json"
        filepath = self._output_directory / filename
        
        # Write JSON file
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2)
        
        return str(filepath)
    
    def generate_html_report(
        self,
        json_report_path: str
    ) -> str:
        """Generate HTML report from JSON report.
        
        Args:
            json_report_path: Path to JSON report file
            
        Returns:
            Path to generated HTML report file
        """
        # Load JSON report
        with open(json_report_path, 'r') as f:
            report = json.load(f)
        
        # Generate HTML
        html_content = self._create_html_content(report)
        
        # Write HTML file
        html_path = Path(json_report_path).with_suffix('.html')
        with open(html_path, 'w') as f:
            f.write(html_content)
        
        return str(html_path)
    
    def _create_html_content(self, report: Dict[str, Any]) -> str:
        """Create HTML content from report data.
        
        Args:
            report: Report dictionary
            
        Returns:
            HTML content string
        """
        results_html = ""
        for result in report.get("results", []):
            engine = result.get("engine", "unknown")
            mcups = result.get("mcups", 0.0)
            total_time = result.get("total_time", 0.0)
            speedup = result.get("speedup", 1.0)
            
            results_html += f"""
            <tr>
                <td>{engine}</td>
                <td>{mcups:.2f}</td>
                <td>{total_time:.2f}s</td>
                <td>{speedup:.1f}x</td>
            </tr>
            """
        
        html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Conway's Game of Life Benchmark Report</title>
    <style>
        body {{
            font-family: 'Courier New', monospace;
            background-color: #0d1117;
            color: #c9d1d9;
            margin: 20px;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
        }}
        h1 {{
            color: #58a6ff;
        }}
        h2 {{
            color: #79c0ff;
            border-bottom: 1px solid #30363d;
            padding-bottom: 10px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
            background-color: #161b22;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border: 1px solid #30363d;
        }}
        th {{
            background-color: #21262d;
            color: #58a6ff;
        }}
        tr:nth-child(even) {{
            background-color: #0d1117;
        }}
        .metric {{
            display: inline-block;
            margin: 10px 20px 10px 0;
            padding: 10px;
            background-color: #161b22;
            border: 1px solid #30363d;
            border-radius: 4px;
        }}
        .metric-label {{
            color: #8b949e;
            font-size: 0.9em;
        }}
        .metric-value {{
            color: #58a6ff;
            font-size: 1.2em;
            font-weight: bold;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Conway's Game of Life HPC Benchmark Report</h1>
        
        <div class="metric">
            <div class="metric-label">Timestamp</div>
            <div class="metric-value">{report.get('timestamp', 'N/A')}</div>
        </div>
        
        <div class="metric">
            <div class="metric-label">Grid Size</div>
            <div class="metric-value">{report['config']['width']}x{report['config']['height']}</div>
        </div>
        
        <div class="metric">
            <div class="metric-label">Generations</div>
            <div class="metric-value">{report['config']['generations']}</div>
        </div>
        
        <h2>Hardware Information</h2>
        <table>
            <tr>
                <th>Property</th>
                <th>Value</th>
            </tr>
            <tr>
                <td>Logical Cores</td>
                <td>{report['hardware'].get('logical_cores', 'N/A')}</td>
            </tr>
            <tr>
                <td>Physical Cores</td>
                <td>{report['hardware'].get('physical_cores', 'N/A')}</td>
            </tr>
            <tr>
                <td>Python Version</td>
                <td>{report['hardware'].get('platform', {}).get('python_version', 'N/A')}</td>
            </tr>
        </table>
        
        <h2>Performance Results</h2>
        <table>
            <tr>
                <th>Engine</th>
                <th>MCUPS</th>
                <th>Total Time</th>
                <th>Speedup</th>
            </tr>
            {results_html}
        </table>
        
        {self._create_system_stats_section(report)}
    </div>
</body>
</html>
        """
        return html
    
    def _create_system_stats_section(self, report: Dict[str, Any]) -> str:
        """Create system statistics section for HTML.
        
        Args:
            report: Report dictionary
            
        Returns:
            HTML string for system stats section
        """
        if "system_stats" not in report:
            return ""
        
        stats = report["system_stats"]
        return f"""
        <h2>System Statistics</h2>
        <table>
            <tr>
                <th>Metric</th>
                <th>Value</th>
            </tr>
            <tr>
                <td>Average CPU Usage</td>
                <td>{stats.get('avg_cpu', 0.0):.1f}%</td>
            </tr>
            <tr>
                <td>Peak Memory Usage</td>
                <td>{stats.get('peak_memory_percent', 0.0):.1f}%</td>
            </tr>
        </table>
        """
