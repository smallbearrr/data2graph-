#!/usr/bin/env python3
"""Generate network and flow diagrams from CSV data."""

import argparse
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd


plt.rcParams.update({"savefig.dpi": 300, "font.size": 10})


def ensure_output(output_path: str) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def load_frame(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def save_figure(output_path: str) -> None:
    path = ensure_output(output_path)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved figure to {path}")


def require_columns(frame: pd.DataFrame, columns) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def hierarchy_layout(graph: nx.DiGraph, root: str, width: float = 1.0, vert_gap: float = 0.22, vert_loc: float = 0.0, x_center: float = 0.5) -> Dict[str, Tuple[float, float]]:
    children = list(graph.successors(root))
    if not children:
        return {root: (x_center, vert_loc)}
    positions = {root: (x_center, vert_loc)}
    dx = width / max(len(children), 1)
    next_x = x_center - width / 2.0 - dx / 2.0
    for child in children:
        next_x += dx
        positions.update(hierarchy_layout(graph, child, width=dx, vert_gap=vert_gap, vert_loc=vert_loc - vert_gap, x_center=next_x))
    return positions


def plot_network(frame: pd.DataFrame, source_col: str, target_col: str, weight_col: str, output_path: str) -> None:
    require_columns(frame, [source_col, target_col])
    graph = nx.from_pandas_edgelist(frame, source=source_col, target=target_col, edge_attr=weight_col if weight_col in frame.columns else None, create_using=nx.Graph())
    positions = nx.spring_layout(graph, seed=42)
    edge_widths = [graph[u][v].get(weight_col, 1.0) if weight_col in frame.columns else 1.0 for u, v in graph.edges()]
    width_scale = max(edge_widths) if edge_widths else 1.0
    normalized_widths = [1.0 + 4.0 * width / width_scale for width in edge_widths]
    plt.figure(figsize=(10, 8))
    nx.draw_networkx(graph, pos=positions, with_labels=True, node_size=1400, font_size=9, width=normalized_widths, edge_color="#7f7f7f", node_color="#9ecae1")
    plt.title("Network Diagram", fontsize=14, fontweight="bold")
    plt.axis("off")
    save_figure(output_path)


def plot_tree(frame: pd.DataFrame, source_col: str, target_col: str, output_path: str, root: str = None) -> None:
    require_columns(frame, [source_col, target_col])
    graph = nx.from_pandas_edgelist(frame, source=source_col, target=target_col, create_using=nx.DiGraph())
    roots = [node for node, indegree in graph.in_degree() if indegree == 0]
    root_node = root or (roots[0] if roots else next(iter(graph.nodes())))
    positions = hierarchy_layout(graph, root_node)
    plt.figure(figsize=(11, 8))
    nx.draw_networkx(graph, pos=positions, with_labels=True, node_size=1700, font_size=9, arrows=True, node_color="#c7e9c0", edge_color="#636363")
    plt.title("Tree Diagram", fontsize=14, fontweight="bold")
    plt.axis("off")
    save_figure(output_path)


def plot_timeline(frame: pd.DataFrame, label_col: str, start_col: str, end_col: str, output_path: str) -> None:
    require_columns(frame, [label_col, start_col, end_col])
    timeline_frame = frame[[label_col, start_col, end_col]].dropna().copy()
    timeline_frame[start_col] = pd.to_datetime(timeline_frame[start_col])
    timeline_frame[end_col] = pd.to_datetime(timeline_frame[end_col])
    timeline_frame = timeline_frame.sort_values(start_col).reset_index(drop=True)
    fig, axis = plt.subplots(figsize=(13, 7))
    for index, row in timeline_frame.iterrows():
        start_num = mdates.date2num(row[start_col])
        end_num = mdates.date2num(row[end_col])
        axis.broken_barh([(start_num, end_num - start_num)], (index - 0.35, 0.7), facecolors="#4c78a8")
    axis.set_yticks(range(len(timeline_frame)))
    axis.set_yticklabels(timeline_frame[label_col].astype(str))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    axis.xaxis_date()
    plt.xticks(rotation=35, ha="right")
    axis.set_title("Timeline", fontsize=14, fontweight="bold")
    save_figure(output_path)


def plot_sankey(frame: pd.DataFrame, source_col: str, target_col: str, value_col: str, output_path: str) -> None:
    require_columns(frame, [source_col, target_col, value_col])
    try:
        import plotly.graph_objects as go
    except ImportError as error:
        raise RuntimeError("Sankey diagram requires plotly. Install it with `pip install plotly kaleido`.") from error
    sankey_frame = frame[[source_col, target_col, value_col]].dropna().copy()
    labels = pd.Index(pd.concat([sankey_frame[source_col], sankey_frame[target_col]], ignore_index=True).unique())
    index_map = {label: position for position, label in enumerate(labels)}
    figure = go.Figure(go.Sankey(node=dict(label=labels.tolist(), pad=18, thickness=18), link=dict(source=sankey_frame[source_col].map(index_map), target=sankey_frame[target_col].map(index_map), value=sankey_frame[value_col])))
    figure.update_layout(title="Sankey Diagram", font_size=12)
    output = ensure_output(output_path)
    if output.suffix.lower() == ".html":
        figure.write_html(str(output))
        print(f"Saved figure to {output}")
        return
    try:
        figure.write_image(str(output), scale=2)
        print(f"Saved figure to {output}")
    except Exception:
        fallback = output.with_suffix(".html")
        figure.write_html(str(fallback))
        print(f"Static export unavailable. Saved interactive figure to {fallback}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate network and flow diagrams from CSV data")
    parser.add_argument("csv_path", help="Input CSV file")
    parser.add_argument("--diagram-type", required=True, choices=["network", "tree", "timeline", "sankey"])
    parser.add_argument("--output", required=True, help="Output image or html path")
    parser.add_argument("--source-col", default="source", help="Source column")
    parser.add_argument("--target-col", default="target", help="Target column")
    parser.add_argument("--weight-col", default="weight", help="Weight column for network")
    parser.add_argument("--value-col", default="value", help="Value column for sankey")
    parser.add_argument("--label-col", default="label", help="Label column for timeline")
    parser.add_argument("--start-col", default="start", help="Start column for timeline")
    parser.add_argument("--end-col", default="end", help="End column for timeline")
    parser.add_argument("--root", help="Root node for tree diagrams")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    frame = load_frame(args.csv_path)
    if args.diagram_type == "network":
        plot_network(frame, args.source_col, args.target_col, args.weight_col, args.output)
    elif args.diagram_type == "tree":
        plot_tree(frame, args.source_col, args.target_col, args.output, args.root)
    elif args.diagram_type == "timeline":
        plot_timeline(frame, args.label_col, args.start_col, args.end_col, args.output)
    elif args.diagram_type == "sankey":
        plot_sankey(frame, args.source_col, args.target_col, args.value_col, args.output)


if __name__ == "__main__":
    main()
