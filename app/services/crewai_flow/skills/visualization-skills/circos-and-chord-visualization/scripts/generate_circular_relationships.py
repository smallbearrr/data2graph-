#!/usr/bin/env python3
"""Generate circular relationship diagrams from edge-list CSV data."""

import argparse
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath


plt.rcParams.update({"savefig.dpi": 300, "font.size": 10})


def ensure_output(output_path: str) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def load_edges(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def save_figure(output_path: str) -> None:
    path = ensure_output(output_path)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved figure to {path}")


def build_matrix(frame: pd.DataFrame, source_col: str, target_col: str, value_col: str) -> Tuple[np.ndarray, list]:
    required = [source_col, target_col, value_col]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    labels = pd.Index(pd.concat([frame[source_col], frame[target_col]], ignore_index=True).dropna().unique())
    index_map: Dict[str, int] = {label: position for position, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=float)
    for _, row in frame[[source_col, target_col, value_col]].dropna().iterrows():
        source_index = index_map[row[source_col]]
        target_index = index_map[row[target_col]]
        value = float(row[value_col])
        matrix[source_index, target_index] += value
        matrix[target_index, source_index] += value
    return matrix, labels.tolist()


def arc_layout(matrix: np.ndarray) -> Tuple[np.ndarray, list]:
    totals = matrix.sum(axis=1) + 1e-9
    gap = 0.035
    total_arc = 2.0 * np.pi - len(matrix) * gap
    angles = totals / totals.sum() * total_arc
    starts = []
    current = 0.0
    for angle in angles:
        starts.append(current)
        current += float(angle) + gap
    return angles, starts


def draw_curve(axis, start_angle: float, end_angle: float, color: str, line_width: float, radius: float = 0.88, alpha: float = 0.55) -> None:
    x1, y1 = radius * np.cos(start_angle), radius * np.sin(start_angle)
    x2, y2 = radius * np.cos(end_angle), radius * np.sin(end_angle)
    vertices = [(x1, y1), (0.0, 0.0), (x2, y2)]
    codes = [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3]
    patch = mpatches.PathPatch(MplPath(vertices, codes), facecolor="none", edgecolor=color, linewidth=line_width, alpha=alpha)
    axis.add_patch(patch)


def draw_circular_chart(matrix: np.ndarray, labels: list, output_path: str, mode: str, min_value: float) -> None:
    angles, starts = arc_layout(matrix)
    totals = matrix.sum(axis=1) + matrix.sum(axis=0)
    colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))
    fig, axis = plt.subplots(figsize=(10, 10))
    axis.set_aspect("equal")
    axis.set_xlim(-1.55, 1.55)
    axis.set_ylim(-1.55, 1.55)
    axis.axis("off")
    outer_radius = 1.0
    inner_width = 0.12 if mode != "circos" else 0.18
    for index, label in enumerate(labels):
        theta1 = np.degrees(starts[index])
        theta2 = np.degrees(starts[index] + angles[index])
        wedge = mpatches.Wedge((0, 0), outer_radius, theta1, theta2, width=inner_width, facecolor=colors[index], edgecolor="white", linewidth=2)
        axis.add_patch(wedge)
        middle = starts[index] + angles[index] / 2.0
        text_radius = 1.2 if mode != "circos" else 1.28
        axis.text(text_radius * np.cos(middle), text_radius * np.sin(middle), str(label), ha="center", va="center", fontsize=10, fontweight="bold")
        if mode == "circos":
            bar_height = 0.18 * (totals[index] / totals.max() if totals.max() else 0.0)
            track = mpatches.Wedge((0, 0), outer_radius + 0.22 + bar_height, theta1, theta2, width=max(bar_height, 0.03), facecolor=colors[index], edgecolor="none", alpha=0.6)
            axis.add_patch(track)
    matrix_max = matrix.max() if matrix.size else 1.0
    for source_index in range(len(labels)):
        for target_index in range(source_index + 1, len(labels)):
            value = matrix[source_index, target_index]
            if value <= 0 or value < min_value:
                continue
            angle_a = starts[source_index] + angles[source_index] / 2.0
            angle_b = starts[target_index] + angles[target_index] / 2.0
            width = 1.0 + 5.0 * value / matrix_max
            alpha = 0.35 if mode == "non_ribbon_chord" else 0.6
            radius = 0.86 if mode == "circos" else 0.9
            draw_curve(axis, angle_a, angle_b, color=colors[source_index], line_width=width, radius=radius, alpha=alpha)
    title_map = {
        "chord": "Chord Diagram",
        "non_ribbon_chord": "Non-Ribbon Chord Diagram",
        "circos": "Circos Plot",
    }
    axis.set_title(title_map[mode], fontsize=14, fontweight="bold", pad=20)
    save_figure(output_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate chord or circos-style diagrams from an edge-list CSV")
    parser.add_argument("csv_path", help="Input edge-list CSV file")
    parser.add_argument("--chart-type", required=True, choices=["chord", "non_ribbon_chord", "circos"])
    parser.add_argument("--output", required=True, help="Output image path")
    parser.add_argument("--source-col", default="source", help="Source column")
    parser.add_argument("--target-col", default="target", help="Target column")
    parser.add_argument("--value-col", default="value", help="Value column")
    parser.add_argument("--min-value", type=float, default=0.0, help="Hide links below this value")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    frame = load_edges(args.csv_path)
    matrix, labels = build_matrix(frame, args.source_col, args.target_col, args.value_col)
    draw_circular_chart(matrix, labels, args.output, args.chart_type, args.min_value)


if __name__ == "__main__":
    main()
