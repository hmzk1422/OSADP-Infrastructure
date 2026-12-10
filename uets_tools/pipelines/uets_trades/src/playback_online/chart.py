"""Multi-path graph renderer for UETS playback.

Produces high-fidelity terminal multi-path ASCII/Unicode charts and HTML visualizations
displaying the equity paths returned by Purged Walk-Forward, CPCV, and Monte Carlo.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np


def render_multi_path_chart(
    equity_paths: Sequence[Sequence[float]],
    labels: Sequence[str] | None = None,
    width: int = 78,
    height: int = 18,
    title: str = "EQUITY PATHS",
) -> str:
    """Render multiple equity paths into a multi-path terminal ASCII graph."""
    if not equity_paths or all(len(path) == 0 for path in equity_paths):
        return f"\n--- {title} ---\n(no equity paths recorded)\n"

    # Normalize paths to common length and compute global min/max
    min_val = min(min(p) for p in equity_paths if len(p) > 0)
    max_val = max(max(p) for p in equity_paths if len(p) > 0)
    if math.isclose(min_val, max_val):
        max_val += 1.0
        min_val -= 1.0

    chart_lines: list[list[str]] = [[" " for _ in range(width)] for _ in range(height)]

    # Draw grid/axes
    for r in range(height):
        chart_lines[r][0] = "|"
    for c in range(width):
        chart_lines[height - 1][c] = "_"

    # Resample and plot each path
    # Use distinct symbols for paths: '.', ':', '-', '=', '#'
    palette = ["·", "•", "▪", "▫", "◆", "◇", "*", "x"]
    for path_idx, path in enumerate(equity_paths):
        sym = palette[path_idx % len(palette)]
        path_arr = np.array(path, dtype=np.float64)
        if len(path_arr) < 2:
            continue
        xs = np.linspace(0, len(path_arr) - 1, width - 2)
        resampled = np.interp(xs, np.arange(len(path_arr)), path_arr)

        for col_idx, val in enumerate(resampled):
            # calculate row (0 = top, height-1 = bottom)
            norm = (val - min_val) / (max_val - min_val)
            row_idx = int((1.0 - norm) * (height - 2))
            row_idx = max(0, min(height - 2, row_idx))
            chart_lines[row_idx][col_idx + 1] = sym

    # Format output with header and y-axis labels
    lines = [
        f"\n┌─ {title} " + "─" * max(0, width - len(title) - 4) + "┐",
        f"│ Max: {max_val:>10.2f} " + " " * max(0, width - 17) + "│",
    ]
    for r in range(height):
        val_at_row = max_val - (r / (height - 1)) * (max_val - min_val)
        axis_label = f"{val_at_row:>8.1f} |"
        grid_row = "".join(chart_lines[r][1:])
        lines.append(f"│ {axis_label}{grid_row} │")

    lines.append(f"│ Min: {min_val:>10.2f} " + " " * max(0, width - 17) + "│")
    lines.append(f"│ Total Paths: {len(equity_paths):<5}" + " " * max(0, width - 18) + "│")
    lines.append("└" + "─" * (width + 2) + "┘\n")
    return "\n".join(lines)


def export_html_chart(
    equity_paths: Sequence[Sequence[float]],
    output_path: Path,
    title: str = "Playback Equity Paths",
) -> None:
    """Save HTML multiple path chart."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    paths_data = [list(p) for p in equity_paths]
    html = f"""<!DOCTYPE html>
<html>
<head>
    <title>{title}</title>
    <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
    <style>body {{ font-family: sans-serif; background: #121212; color: #fff; margin: 20px; }}</style>
</head>
<body>
    <h2>{title}</h2>
    <div id="chart" style="width: 100%; height: 700px;"></div>
    <script>
        const paths = {paths_data};
        const traces = paths.map((p, i) => ({{
            y: p,
            type: 'scatter',
            mode: 'lines',
            name: 'Path ' + (i + 1),
            line: {{ width: 1.5 }}
        }}));
        const layout = {{
            title: '{title}',
            paper_bgcolor: '#1e1e1e',
            plot_bgcolor: '#1e1e1e',
            font: {{ color: '#ccc' }},
            xaxis: {{ title: 'Step / Bar', gridcolor: '#333' }},
            yaxis: {{ title: 'Equity ($)', gridcolor: '#333' }}
        }};
        Plotly.newPlot('chart', traces, layout);
    </script>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")
