---
name: visualization-skills
description: Umbrella visualization skill. Use specialized sub-skills first and fall back to this skill for generic plotting requests.
tags: [visualization, plot, chart, graph, figure, data-viz]
---

# Visualization Skills (Umbrella)

This is the umbrella visualization skill. It replaces the old `visualization-generator` role.

## Routing

- Prefer specialized skills under `visualization-skills/*` when the request is specific:
	- `advanced-scientific-plots`
	- `bio-data-visualization-circos-plots`
	- `bio-data-visualization-network-visualization`
	- `bio-tcr-bcr-analysis-repertoire-visualization`
	- `scientific-visualization`
	- `color-palette`
	- `paper-figure-color-palettes`
	- `circos-and-chord-visualization`
	- `financial-market-charts`
	- `geospatial-visualization`
	- `hierarchical-and-matrix-visualization`
	- `network-and-flow-diagrams`
- Use this umbrella skill as fallback when the request is generic or spans multiple chart families.
- Route requests asking for paper-style palettes, top-journal figure palettes, or RGB/HEX figure color cards to `paper-figure-color-palettes`.
- Route genomics circos requests, biological network requests, and immune repertoire figure requests to the corresponding bio visualization sub-skills before using generic chart skills.

## Global Rules

- Save all figures to `results/`.
- Do not use `plt.show()`.
- Use English-only text in titles, labels, and legends.
- Keep plots reproducible and data-grounded; no demo/mock values.
- Use clean scientific figure defaults: white background, clear typography, readable labels, and consistent method/group encoding across panels.
- Choose colors that support the data comparison; avoid rainbow/jet colormaps unless explicitly requested or semantically justified.

## Supported Chart Types

- Scatter Plot
- Bubble Plot with Encircling
- Scatter Plot with Linear Regression Line
- Jitter Plot
- Count Plot
- Marginal Histogram
- Marginal Boxplot
- Correlogram
- Pairwise Plot
- Diverging Bar Chart
- Diverging Text
- Diverging Dot Plot
- Diverging Lollipop Chart
- Area Chart
- Ordered Bar Chart
- Lollipop Chart
- Dot Plot
- Slope Chart
- Dumbbell Plot
- Histogram (Continuous)
- Histogram (Categorical)
- Density Plot
- Density Curve with Histogram
- Joy Plot
- Distributed Dot Plot
- Box Plot
- Dot + Box Plot
- Violin Plot
- Population Pyramid
- Categorical Plot
- Waffle Chart
- Pie Chart
- Treemap
- Bar Chart
- Time Series Plot
- Time Series with Peaks and Troughs
- ACF / PACF Plot
- Cross Correlation Plot
- Time Series Decomposition Plot
- Multiple Time Series Plot
- Secondary Y Axis Plot
- Time Series with Error Bands
- Stacked Area Chart
- Unstacked Area Chart
- Calendar Heatmap
- Seasonal Plot
- Dendrogram
- Cluster Plot
- Andrews Curve
- Parallel Coordinates

