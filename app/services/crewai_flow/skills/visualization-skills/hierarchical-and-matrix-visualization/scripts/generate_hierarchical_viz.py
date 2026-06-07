#!/usr/bin/env python3
"""Generate hierarchical and matrix visualizations from CSV data."""

import argparse
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


plt.rcParams.update({"savefig.dpi": 300, "font.size": 10})
sns.set_style("whitegrid")


def ensure_output(output_path: str) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def load_frame(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def save_matplotlib(output_path: str) -> None:
    path = ensure_output(output_path)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved figure to {path}")


def save_plotly(figure, output_path: str) -> None:
    path = ensure_output(output_path)
    if path.suffix.lower() == ".html":
        figure.write_html(str(path))
        print(f"Saved figure to {path}")
        return
    try:
        figure.write_image(str(path), scale=2)
        print(f"Saved figure to {path}")
    except Exception:
        fallback = path.with_suffix(".html")
        figure.write_html(str(fallback))
        print(f"Static export unavailable. Saved interactive figure to {fallback}")


def require_columns(frame: pd.DataFrame, columns) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def plot_heatmap(frame: pd.DataFrame, output_path: str) -> None:
    numeric = frame.select_dtypes(include="number")
    if numeric.empty:
        raise ValueError("Heatmap requires numeric columns.")
    plt.figure(figsize=(10, 8))
    sns.heatmap(numeric.corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0)
    plt.title("Heatmap", fontsize=14, fontweight="bold")
    save_matplotlib(output_path)


def plot_gantt(frame: pd.DataFrame, task_col: str, start_col: str, end_col: str, output_path: str) -> None:
    require_columns(frame, [task_col, start_col, end_col])
    gantt = frame[[task_col, start_col, end_col]].dropna().copy()
    gantt[start_col] = pd.to_datetime(gantt[start_col])
    gantt[end_col] = pd.to_datetime(gantt[end_col])
    gantt = gantt.sort_values(start_col).reset_index(drop=True)
    fig, axis = plt.subplots(figsize=(13, 7))
    for index, row in gantt.iterrows():
        start_num = mdates.date2num(row[start_col])
        end_num = mdates.date2num(row[end_col])
        axis.broken_barh([(start_num, end_num - start_num)], (index - 0.35, 0.7), facecolors="#59a14f")
    axis.set_yticks(range(len(gantt)))
    axis.set_yticklabels(gantt[task_col].astype(str))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    axis.xaxis_date()
    plt.xticks(rotation=35, ha="right")
    axis.set_title("Gantt Chart", fontsize=14, fontweight="bold")
    save_matplotlib(output_path)


def plot_parallel_sets(frame: pd.DataFrame, dimensions, output_path: str) -> None:
    try:
        import plotly.express as px
    except ImportError as error:
        raise RuntimeError("Parallel sets require plotly. Install it with `pip install plotly kaleido`.") from error
    require_columns(frame, dimensions)
    figure = px.parallel_categories(frame, dimensions=dimensions, color=None, title="Parallel Sets")
    save_plotly(figure, output_path)


def plot_treemap(frame: pd.DataFrame, path_columns, value_col: str, output_path: str) -> None:
    try:
        import plotly.express as px
    except ImportError as error:
        raise RuntimeError("Treemap requires plotly. Install it with `pip install plotly kaleido`.") from error
    require_columns(frame, [*path_columns, value_col])
    figure = px.treemap(frame, path=path_columns, values=value_col, title="Treemap")
    save_plotly(figure, output_path)


def plot_sunburst(frame: pd.DataFrame, path_columns, value_col: str, output_path: str) -> None:
    try:
        import plotly.express as px
    except ImportError as error:
        raise RuntimeError("Sunburst requires plotly. Install it with `pip install plotly kaleido`.") from error
    require_columns(frame, [*path_columns, value_col])
    figure = px.sunburst(frame, path=path_columns, values=value_col, title="Sunburst Diagram")
    save_plotly(figure, output_path)


def plot_word_cloud(frame: pd.DataFrame, text_col: str, weight_col: str, output_path: str) -> None:
    require_columns(frame, [text_col, weight_col])
    try:
        from wordcloud import WordCloud
    except ImportError as error:
        raise RuntimeError("Word cloud requires the `wordcloud` package. Install it with `pip install wordcloud`.") from error
    frequencies = frame[[text_col, weight_col]].dropna().groupby(text_col)[weight_col].sum().to_dict()
    cloud = WordCloud(width=1400, height=800, background_color="white", colormap="viridis")
    image = cloud.generate_from_frequencies(frequencies)
    plt.figure(figsize=(14, 8))
    plt.imshow(image, interpolation="bilinear")
    plt.axis("off")
    plt.title("Word Cloud", fontsize=14, fontweight="bold")
    save_matplotlib(output_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate hierarchical and matrix visualizations from CSV data")
    parser.add_argument("csv_path", help="Input CSV file")
    parser.add_argument("--chart-type", required=True, choices=["heatmap", "gantt", "parallel_sets", "treemap", "sunburst", "word_cloud"])
    parser.add_argument("--output", required=True, help="Output image or html path")
    parser.add_argument("--task-col", default="task", help="Task column for gantt")
    parser.add_argument("--start-col", default="start", help="Start column for gantt")
    parser.add_argument("--end-col", default="end", help="End column for gantt")
    parser.add_argument("--dimensions", nargs="+", help="Ordered categorical columns for parallel sets")
    parser.add_argument("--path-cols", nargs="+", help="Hierarchy path columns for treemap and sunburst")
    parser.add_argument("--value-col", default="value", help="Value column")
    parser.add_argument("--text-col", default="text", help="Text column for word cloud")
    parser.add_argument("--weight-col", default="weight", help="Weight column for word cloud")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    frame = load_frame(args.csv_path)
    if args.chart_type == "heatmap":
        plot_heatmap(frame, args.output)
    elif args.chart_type == "gantt":
        plot_gantt(frame, args.task_col, args.start_col, args.end_col, args.output)
    elif args.chart_type == "parallel_sets":
        if not args.dimensions:
            raise ValueError("parallel_sets requires --dimensions")
        plot_parallel_sets(frame, args.dimensions, args.output)
    elif args.chart_type == "treemap":
        if not args.path_cols:
            raise ValueError("treemap requires --path-cols")
        plot_treemap(frame, args.path_cols, args.value_col, args.output)
    elif args.chart_type == "sunburst":
        if not args.path_cols:
            raise ValueError("sunburst requires --path-cols")
        plot_sunburst(frame, args.path_cols, args.value_col, args.output)
    elif args.chart_type == "word_cloud":
        plot_word_cloud(frame, args.text_col, args.weight_col, args.output)


if __name__ == "__main__":
    main()
