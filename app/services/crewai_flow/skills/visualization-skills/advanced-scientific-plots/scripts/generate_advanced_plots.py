#!/usr/bin/env python3
"""Generate advanced scientific plots from CSV data."""

import argparse
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pandas.plotting import parallel_coordinates


sns.set_style("whitegrid")
plt.rcParams.update({"savefig.dpi": 300, "font.size": 10})


def ensure_output(output_path: str) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def load_frame(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def require_columns(frame: pd.DataFrame, columns: List[str]) -> None:
    missing = [column for column in columns if column and column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def save_current_figure(output_path: str) -> None:
    path = ensure_output(output_path)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved figure to {path}")


def plot_parallel(frame: pd.DataFrame, class_col: str, value_cols: List[str], output_path: str) -> None:
    require_columns(frame, [class_col, *value_cols])
    plot_frame = frame[[class_col, *value_cols]].dropna().copy()
    plt.figure(figsize=(12, 7))
    parallel_coordinates(plot_frame, class_col=class_col, colormap="viridis", alpha=0.6)
    plt.title("Parallel Coordinates Plot", fontsize=14, fontweight="bold")
    plt.xticks(rotation=20, ha="right")
    save_current_figure(output_path)


def plot_marimekko(frame: pd.DataFrame, x_col: str, category_col: str, value_col: str, output_path: str) -> None:
    require_columns(frame, [x_col, category_col, value_col])
    pivot = frame.pivot_table(index=x_col, columns=category_col, values=value_col, aggfunc="sum", fill_value=0)
    totals = pivot.sum(axis=1).to_numpy(dtype=float)
    if np.isclose(totals.sum(), 0.0):
        raise ValueError("Marimekko chart requires non-zero aggregated values.")
    widths = totals / totals.sum()
    left_positions = np.concatenate(([0.0], np.cumsum(widths[:-1])))
    heights_base = np.zeros(len(pivot), dtype=float)
    row_totals = pivot.sum(axis=1).replace(0, np.nan).to_numpy(dtype=float)
    fig, axis = plt.subplots(figsize=(12, 7))
    color_map = plt.get_cmap("tab20")
    for index, category in enumerate(pivot.columns):
        values = pivot[category].to_numpy(dtype=float)
        fractions = np.divide(values, row_totals, out=np.zeros_like(values), where=~np.isnan(row_totals))
        axis.bar(left_positions, fractions, width=widths, bottom=heights_base, align="edge", color=color_map(index), label=str(category))
        heights_base += fractions
    centers = left_positions + widths / 2.0
    axis.set_xticks(centers)
    axis.set_xticklabels(pivot.index.astype(str), rotation=20, ha="right")
    axis.set_ylabel("Within-group proportion")
    axis.set_title("Marimekko Chart", fontsize=14, fontweight="bold")
    axis.legend(title=category_col, bbox_to_anchor=(1.02, 1), loc="upper left")
    save_current_figure(output_path)


def plot_spiral(frame: pd.DataFrame, x_col: str, value_col: str, cycles: float, output_path: str) -> None:
    require_columns(frame, [x_col, value_col])
    plot_frame = frame[[x_col, value_col]].dropna().copy().reset_index(drop=True)
    values = plot_frame[value_col].to_numpy(dtype=float)
    if len(values) == 0:
        raise ValueError("Spiral plot requires at least one numeric value.")
    theta = np.linspace(0.0, cycles * 2.0 * np.pi, len(plot_frame))
    value_range = values.max() - values.min()
    radius = 1.0 + (values - values.min()) / (value_range if value_range else 1.0)
    fig, axis = plt.subplots(figsize=(9, 9), subplot_kw={"projection": "polar"})
    scatter = axis.scatter(theta, radius, c=values, cmap="viridis", s=70, alpha=0.85)
    axis.plot(theta, radius, color="steelblue", linewidth=1.2, alpha=0.65)
    axis.set_title("Spiral Plot", fontsize=14, fontweight="bold", pad=20)
    fig.colorbar(scatter, ax=axis, pad=0.12, label=value_col)
    save_current_figure(output_path)


def plot_stream(frame: pd.DataFrame, x_col: str, category_col: str, value_col: str, output_path: str) -> None:
    require_columns(frame, [x_col, category_col, value_col])
    pivot = frame.pivot_table(index=x_col, columns=category_col, values=value_col, aggfunc="sum", fill_value=0)
    pivot = pivot.sort_index()
    x_positions = np.arange(len(pivot))
    fig, axis = plt.subplots(figsize=(12, 7))
    axis.stackplot(x_positions, pivot.T.to_numpy(dtype=float), labels=[str(item) for item in pivot.columns], alpha=0.9)
    axis.set_xticks(x_positions)
    axis.set_xticklabels(pivot.index.astype(str), rotation=30, ha="right")
    axis.set_title("Stream Graph", fontsize=14, fontweight="bold")
    axis.set_ylabel(value_col)
    axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    save_current_figure(output_path)


def plot_bullet(frame: pd.DataFrame, category_col: str, value_col: str, target_col: str, output_path: str) -> None:
    require_columns(frame, [category_col, value_col, target_col])
    plot_frame = frame[[category_col, value_col, target_col]].dropna().copy().sort_values(value_col)
    positions = np.arange(len(plot_frame))
    fig, axis = plt.subplots(figsize=(11, 7))
    axis.barh(positions, plot_frame[target_col], color="#d9d9d9", height=0.7, label="Target")
    axis.barh(positions, plot_frame[value_col], color="#4c78a8", height=0.42, label="Actual")
    axis.scatter(plot_frame[target_col], positions, color="black", marker="|", s=450, linewidths=2)
    axis.set_yticks(positions)
    axis.set_yticklabels(plot_frame[category_col].astype(str))
    axis.set_xlabel(value_col)
    axis.set_title("Bullet Graph", fontsize=14, fontweight="bold")
    axis.legend(loc="lower right")
    save_current_figure(output_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate advanced scientific plots from a CSV file")
    parser.add_argument("csv_path", help="Input CSV file")
    parser.add_argument("--plot-type", required=True, choices=["parallel_coordinates", "marimekko", "spiral", "stream", "bullet"])
    parser.add_argument("--output", required=True, help="Output image path")
    parser.add_argument("--class-col", help="Class/group column for parallel coordinates")
    parser.add_argument("--value-cols", nargs="+", help="Numeric columns for parallel coordinates")
    parser.add_argument("--x-col", help="X or grouping column")
    parser.add_argument("--category-col", help="Category column")
    parser.add_argument("--value-col", help="Value column")
    parser.add_argument("--target-col", help="Target column for bullet graph")
    parser.add_argument("--cycles", type=float, default=4.0, help="Number of spiral turns")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    frame = load_frame(args.csv_path)
    if args.plot_type == "parallel_coordinates":
        if not args.class_col or not args.value_cols:
            raise ValueError("parallel_coordinates requires --class-col and --value-cols")
        plot_parallel(frame, args.class_col, args.value_cols, args.output)
    elif args.plot_type == "marimekko":
        plot_marimekko(frame, args.x_col, args.category_col, args.value_col, args.output)
    elif args.plot_type == "spiral":
        plot_spiral(frame, args.x_col, args.value_col, args.cycles, args.output)
    elif args.plot_type == "stream":
        plot_stream(frame, args.x_col, args.category_col, args.value_col, args.output)
    elif args.plot_type == "bullet":
        plot_bullet(frame, args.category_col, args.value_col, args.target_col, args.output)


if __name__ == "__main__":
    main()
