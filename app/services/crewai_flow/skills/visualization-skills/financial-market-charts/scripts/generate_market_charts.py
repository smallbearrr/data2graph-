#!/usr/bin/env python3
"""Generate market-style charts from CSV data."""

import argparse
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle


plt.rcParams.update({"savefig.dpi": 300, "font.size": 10})


def ensure_output(output_path: str) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def load_frame(csv_path: str, date_col: str) -> pd.DataFrame:
    frame = pd.read_csv(csv_path)
    if date_col in frame.columns:
        frame[date_col] = pd.to_datetime(frame[date_col], errors="coerce")
    return frame


def require_columns(frame: pd.DataFrame, columns: List[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def save_figure(output_path: str) -> None:
    path = ensure_output(output_path)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved figure to {path}")


def plot_candlestick(frame: pd.DataFrame, date_col: str, open_col: str, high_col: str, low_col: str, close_col: str, output_path: str) -> None:
    require_columns(frame, [date_col, open_col, high_col, low_col, close_col])
    plot_frame = frame[[date_col, open_col, high_col, low_col, close_col]].dropna().reset_index(drop=True)
    positions = np.arange(len(plot_frame))
    fig, axis = plt.subplots(figsize=(13, 7))
    width = 0.6
    for position, row in plot_frame.iterrows():
        color = "#2ca02c" if row[close_col] >= row[open_col] else "#d62728"
        axis.vlines(position, row[low_col], row[high_col], color=color, linewidth=1.3)
        lower = min(row[open_col], row[close_col])
        height = abs(row[close_col] - row[open_col])
        rectangle = Rectangle((position - width / 2.0, lower), width, height if height else 0.001, facecolor=color, edgecolor=color, alpha=0.8)
        axis.add_patch(rectangle)
    axis.set_xticks(positions)
    axis.set_xticklabels(plot_frame[date_col].dt.strftime("%Y-%m-%d"), rotation=45, ha="right")
    axis.set_title("Candlestick Chart", fontsize=14, fontweight="bold")
    axis.set_ylabel(close_col)
    save_figure(output_path)


def plot_ohlc(frame: pd.DataFrame, date_col: str, open_col: str, high_col: str, low_col: str, close_col: str, output_path: str) -> None:
    require_columns(frame, [date_col, open_col, high_col, low_col, close_col])
    plot_frame = frame[[date_col, open_col, high_col, low_col, close_col]].dropna().reset_index(drop=True)
    positions = np.arange(len(plot_frame))
    fig, axis = plt.subplots(figsize=(13, 7))
    for position, row in plot_frame.iterrows():
        color = "#2ca02c" if row[close_col] >= row[open_col] else "#d62728"
        axis.vlines(position, row[low_col], row[high_col], color=color, linewidth=1.4)
        axis.hlines(row[open_col], position - 0.28, position, color=color, linewidth=1.6)
        axis.hlines(row[close_col], position, position + 0.28, color=color, linewidth=1.6)
    axis.set_xticks(positions)
    axis.set_xticklabels(plot_frame[date_col].dt.strftime("%Y-%m-%d"), rotation=45, ha="right")
    axis.set_title("OHLC Chart", fontsize=14, fontweight="bold")
    axis.set_ylabel(close_col)
    save_figure(output_path)


def build_kagi_vertices(prices: np.ndarray, reversal: float) -> List[Tuple[int, float]]:
    if len(prices) == 0:
        return []
    vertices: List[Tuple[int, float]] = [(0, float(prices[0]))]
    current_x = 0
    current_direction = 0
    pivot = float(prices[0])
    for value in prices[1:]:
        price = float(value)
        if current_direction == 0:
            if abs(price - pivot) >= reversal:
                current_direction = 1 if price > pivot else -1
                vertices.append((current_x, price))
                pivot = price
            continue
        if current_direction > 0 and price >= pivot:
            vertices.append((current_x, price))
            pivot = price
        elif current_direction < 0 and price <= pivot:
            vertices.append((current_x, price))
            pivot = price
        elif current_direction > 0 and pivot - price >= reversal:
            current_x += 1
            vertices.append((current_x, pivot))
            vertices.append((current_x, price))
            current_direction = -1
            pivot = price
        elif current_direction < 0 and price - pivot >= reversal:
            current_x += 1
            vertices.append((current_x, pivot))
            vertices.append((current_x, price))
            current_direction = 1
            pivot = price
    return vertices


def plot_kagi(frame: pd.DataFrame, close_col: str, reversal: float, output_path: str) -> None:
    require_columns(frame, [close_col])
    prices = frame[close_col].dropna().to_numpy(dtype=float)
    vertices = build_kagi_vertices(prices, reversal)
    if len(vertices) < 2:
        raise ValueError("Kagi chart requires enough movement to exceed the reversal amount.")
    fig, axis = plt.subplots(figsize=(10, 7))
    xs, ys = zip(*vertices)
    axis.plot(xs, ys, color="black", linewidth=2.0)
    axis.set_title("Kagi Chart", fontsize=14, fontweight="bold")
    axis.set_xlabel("Reversal segment")
    axis.set_ylabel(close_col)
    save_figure(output_path)


def build_point_figure_columns(prices: np.ndarray, box_size: float, reversal_boxes: int) -> List[Tuple[str, List[int]]]:
    levels = [int(np.floor(price / box_size)) for price in prices]
    if len(levels) < 2:
        return []
    columns: List[Tuple[str, List[int]]] = []
    current_symbol = "X" if levels[1] >= levels[0] else "O"
    current_levels = [levels[0], levels[1]]
    for level in levels[2:]:
        if current_symbol == "X":
            current_top = max(current_levels)
            if level > current_top:
                current_levels.extend(range(current_top + 1, level + 1))
            elif current_top - level >= reversal_boxes:
                columns.append((current_symbol, sorted(set(current_levels))))
                start_level = current_top - 1
                current_symbol = "O"
                current_levels = list(range(start_level, level - 1, -1))
        else:
            current_bottom = min(current_levels)
            if level < current_bottom:
                current_levels.extend(range(current_bottom - 1, level - 1, -1))
            elif level - current_bottom >= reversal_boxes:
                columns.append((current_symbol, sorted(set(current_levels))))
                start_level = current_bottom + 1
                current_symbol = "X"
                current_levels = list(range(start_level, level + 1))
    columns.append((current_symbol, sorted(set(current_levels))))
    return columns


def plot_point_figure(frame: pd.DataFrame, close_col: str, box_size: float, reversal_boxes: int, output_path: str) -> None:
    require_columns(frame, [close_col])
    prices = frame[close_col].dropna().to_numpy(dtype=float)
    columns = build_point_figure_columns(prices, box_size, reversal_boxes)
    if not columns:
        raise ValueError("Point & Figure chart requires at least two close values.")
    all_levels = sorted({level for _, values in columns for level in values})
    fig, axis = plt.subplots(figsize=(max(8, len(columns) * 0.8), 8))
    for column_index, (symbol, levels) in enumerate(columns):
        for level in levels:
            axis.text(column_index, level * box_size, symbol, ha="center", va="center", fontsize=13, color="#1f77b4" if symbol == "X" else "#d62728")
    axis.set_xlim(-0.7, len(columns) - 0.3)
    axis.set_ylim(min(all_levels) * box_size - box_size, max(all_levels) * box_size + box_size)
    axis.set_xticks(range(len(columns)))
    axis.set_xlabel("Column")
    axis.set_ylabel(close_col)
    axis.set_title("Point & Figure Chart", fontsize=14, fontweight="bold")
    save_figure(output_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate market-style charts from CSV data")
    parser.add_argument("csv_path", help="Input CSV file")
    parser.add_argument("--chart-type", required=True, choices=["candlestick", "ohlc", "kagi", "point_and_figure"])
    parser.add_argument("--output", required=True, help="Output image path")
    parser.add_argument("--date-col", default="date", help="Date column name")
    parser.add_argument("--open-col", default="open", help="Open column")
    parser.add_argument("--high-col", default="high", help="High column")
    parser.add_argument("--low-col", default="low", help="Low column")
    parser.add_argument("--close-col", default="close", help="Close column")
    parser.add_argument("--reversal", type=float, default=2.0, help="Kagi reversal amount")
    parser.add_argument("--box-size", type=float, default=1.0, help="Point & Figure box size")
    parser.add_argument("--reversal-boxes", type=int, default=3, help="Point & Figure reversal box count")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    frame = load_frame(args.csv_path, args.date_col)
    if args.chart_type == "candlestick":
        plot_candlestick(frame, args.date_col, args.open_col, args.high_col, args.low_col, args.close_col, args.output)
    elif args.chart_type == "ohlc":
        plot_ohlc(frame, args.date_col, args.open_col, args.high_col, args.low_col, args.close_col, args.output)
    elif args.chart_type == "kagi":
        plot_kagi(frame, args.close_col, args.reversal, args.output)
    elif args.chart_type == "point_and_figure":
        plot_point_figure(frame, args.close_col, args.box_size, args.reversal_boxes, args.output)


if __name__ == "__main__":
    main()
