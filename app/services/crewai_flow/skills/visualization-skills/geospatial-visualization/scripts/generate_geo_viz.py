#!/usr/bin/env python3
"""Generate geospatial visualizations from CSV data."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def ensure_output(output_path: str) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def load_frame(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)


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


def bubble_map(frame: pd.DataFrame, lat_col: str, lon_col: str, value_col: str, text_col: str, output_path: str) -> None:
    import plotly.express as px
    require_columns(frame, [lat_col, lon_col, value_col])
    hover_name = text_col if text_col in frame.columns else None
    figure = px.scatter_geo(frame, lat=lat_col, lon=lon_col, size=value_col, hover_name=hover_name, color=value_col, color_continuous_scale="Viridis", title="Bubble Map")
    save_plotly(figure, output_path)


def choropleth_map(frame: pd.DataFrame, location_col: str, value_col: str, location_mode: str, output_path: str) -> None:
    import plotly.express as px
    require_columns(frame, [location_col, value_col])
    figure = px.choropleth(frame, locations=location_col, color=value_col, locationmode=location_mode, color_continuous_scale="Viridis", title="Choropleth Map")
    save_plotly(figure, output_path)


def connection_map(frame: pd.DataFrame, source_lat_col: str, source_lon_col: str, target_lat_col: str, target_lon_col: str, value_col: str, output_path: str, title: str) -> None:
    import plotly.graph_objects as go
    require_columns(frame, [source_lat_col, source_lon_col, target_lat_col, target_lon_col])
    has_value = value_col in frame.columns
    figure = go.Figure()
    for _, row in frame.dropna(subset=[source_lat_col, source_lon_col, target_lat_col, target_lon_col]).iterrows():
        width = 1.0 + 4.0 * float(row[value_col]) / float(frame[value_col].max()) if has_value and frame[value_col].max() else 1.5
        figure.add_trace(go.Scattergeo(lon=[row[source_lon_col], row[target_lon_col]], lat=[row[source_lat_col], row[target_lat_col]], mode="lines", line=dict(width=width, color="rgba(55, 126, 184, 0.55)"), showlegend=False, hoverinfo="skip"))
    points = pd.concat([
        frame[[source_lat_col, source_lon_col]].rename(columns={source_lat_col: "lat", source_lon_col: "lon"}),
        frame[[target_lat_col, target_lon_col]].rename(columns={target_lat_col: "lat", target_lon_col: "lon"}),
    ], ignore_index=True).drop_duplicates()
    figure.add_trace(go.Scattergeo(lon=points["lon"], lat=points["lat"], mode="markers", marker=dict(size=7, color="#e6550d"), showlegend=False))
    figure.update_layout(title=title, geo=dict(showland=True, landcolor="rgb(243,243,243)", showcountries=True))
    save_plotly(figure, output_path)


def flow_map_circos(frame: pd.DataFrame, source_name_col: str, target_name_col: str, source_lat_col: str, source_lon_col: str, target_lat_col: str, target_lon_col: str, value_col: str, output_path: str) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    require_columns(frame, [source_name_col, target_name_col, source_lat_col, source_lon_col, target_lat_col, target_lon_col, value_col])
    figure = make_subplots(rows=1, cols=2, specs=[[{"type": "scattergeo"}, {"type": "xy"}]], column_widths=[0.58, 0.42], subplot_titles=("Flow Map", "Circos Summary"))
    max_value = float(frame[value_col].max()) if not frame.empty else 1.0
    for _, row in frame.iterrows():
        width = 1.0 + 4.0 * float(row[value_col]) / max_value if max_value else 1.0
        figure.add_trace(go.Scattergeo(lon=[row[source_lon_col], row[target_lon_col]], lat=[row[source_lat_col], row[target_lat_col]], mode="lines", line=dict(width=width, color="rgba(49,130,189,0.5)"), showlegend=False, hoverinfo="skip"), row=1, col=1)
    locations = pd.concat([
        frame[[source_name_col, source_lat_col, source_lon_col]].rename(columns={source_name_col: "name", source_lat_col: "lat", source_lon_col: "lon"}),
        frame[[target_name_col, target_lat_col, target_lon_col]].rename(columns={target_name_col: "name", target_lat_col: "lat", target_lon_col: "lon"}),
    ], ignore_index=True)
    nodes = locations.groupby("name", as_index=False).agg(lat=("lat", "mean"), lon=("lon", "mean"))
    figure.add_trace(go.Scattergeo(lon=nodes["lon"], lat=nodes["lat"], text=nodes["name"], mode="markers+text", textposition="top center", marker=dict(size=8, color="#d95f0e"), showlegend=False), row=1, col=1)
    labels = pd.Index(pd.concat([frame[source_name_col], frame[target_name_col]], ignore_index=True).unique())
    angle = np.linspace(0.0, 2.0 * np.pi, len(labels), endpoint=False)
    x_positions = np.cos(angle)
    y_positions = np.sin(angle)
    label_to_index = {label: index for index, label in enumerate(labels)}
    totals = {label: 0.0 for label in labels}
    for _, row in frame.iterrows():
        totals[row[source_name_col]] += float(row[value_col])
        totals[row[target_name_col]] += float(row[value_col])
    sizes = [12 + 20 * totals[label] / max(totals.values()) if max(totals.values()) else 12 for label in labels]
    figure.add_trace(go.Scatter(x=x_positions, y=y_positions, mode="markers+text", text=labels.tolist(), textposition="top center", marker=dict(size=sizes, color="#9ecae1", line=dict(width=1, color="#3182bd")), showlegend=False), row=1, col=2)
    curve_points = 40
    for _, row in frame.iterrows():
        source_index = label_to_index[row[source_name_col]]
        target_index = label_to_index[row[target_name_col]]
        x0, y0 = x_positions[source_index], y_positions[source_index]
        x2, y2 = x_positions[target_index], y_positions[target_index]
        t_values = np.linspace(0.0, 1.0, curve_points)
        xs = (1 - t_values) ** 2 * x0 + 2 * (1 - t_values) * t_values * 0.0 + t_values ** 2 * x2
        ys = (1 - t_values) ** 2 * y0 + 2 * (1 - t_values) * t_values * 0.0 + t_values ** 2 * y2
        width = 1.0 + 5.0 * float(row[value_col]) / max_value if max_value else 1.0
        figure.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(width=width, color="rgba(49,130,189,0.45)"), hoverinfo="skip", showlegend=False), row=1, col=2)
    figure.update_geos(showland=True, landcolor="rgb(243,243,243)", showcountries=True, row=1, col=1)
    figure.update_xaxes(visible=False, row=1, col=2)
    figure.update_yaxes(visible=False, scaleanchor="x", scaleratio=1, row=1, col=2)
    figure.update_layout(title="Flow Map + Circos", height=700)
    save_plotly(figure, output_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate geospatial visualizations from CSV data")
    parser.add_argument("csv_path", help="Input CSV file")
    parser.add_argument("--chart-type", required=True, choices=["bubble_map", "choropleth_map", "connection_map", "flow_map", "flow_map_circos"])
    parser.add_argument("--output", required=True, help="Output image or html path")
    parser.add_argument("--lat-col", default="lat", help="Latitude column")
    parser.add_argument("--lon-col", default="lon", help="Longitude column")
    parser.add_argument("--value-col", default="value", help="Value column")
    parser.add_argument("--text-col", default="label", help="Text column")
    parser.add_argument("--location-col", default="location", help="Location column for choropleth")
    parser.add_argument("--location-mode", default="ISO-3", help="Plotly choropleth location mode")
    parser.add_argument("--source-name-col", default="source", help="Source location name")
    parser.add_argument("--target-name-col", default="target", help="Target location name")
    parser.add_argument("--source-lat-col", default="source_lat", help="Source latitude column")
    parser.add_argument("--source-lon-col", default="source_lon", help="Source longitude column")
    parser.add_argument("--target-lat-col", default="target_lat", help="Target latitude column")
    parser.add_argument("--target-lon-col", default="target_lon", help="Target longitude column")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    frame = load_frame(args.csv_path)
    if args.chart_type == "bubble_map":
        bubble_map(frame, args.lat_col, args.lon_col, args.value_col, args.text_col, args.output)
    elif args.chart_type == "choropleth_map":
        choropleth_map(frame, args.location_col, args.value_col, args.location_mode, args.output)
    elif args.chart_type == "connection_map":
        connection_map(frame, args.source_lat_col, args.source_lon_col, args.target_lat_col, args.target_lon_col, args.value_col, args.output, "Connection Map")
    elif args.chart_type == "flow_map":
        connection_map(frame, args.source_lat_col, args.source_lon_col, args.target_lat_col, args.target_lon_col, args.value_col, args.output, "Flow Map")
    elif args.chart_type == "flow_map_circos":
        flow_map_circos(frame, args.source_name_col, args.target_name_col, args.source_lat_col, args.source_lon_col, args.target_lat_col, args.target_lon_col, args.value_col, args.output)


if __name__ == "__main__":
    main()
