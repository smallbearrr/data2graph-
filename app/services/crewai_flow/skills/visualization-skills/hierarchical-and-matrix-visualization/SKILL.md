---
name: hierarchical-and-matrix-visualization
description: Hierarchical, matrix, and composition visualization skill for calendar charts, Gantt charts, heatmaps, stem-and-leaf plots, tally charts, timetables, circle packing, donut charts, dot matrix charts, Nightingale rose charts, parallel sets, pictogram charts, pie charts, proportional area charts, sunburst diagrams, treemaps, and word clouds.
allowed-tools: [Read, Write, Edit, Bash]
license: MIT license
tags: [heatmap, matrix, matrix-chart, correlation-matrix, gantt, gantt-chart, calendar-heatmap, treemap, sunburst, circle-packing, parallel-sets, parallel-categories, alluvial, alluvial-diagram, word-cloud, donut-chart, dot-matrix, pictogram, nightingale-rose, radial-area, timetable]
---

# Hierarchical and Matrix Visualization

## Retrieval Keywords

Trigger this skill on requests like heatmap, matrix chart, Gantt chart, calendar heatmap, treemap, sunburst, circle packing, parallel sets, parallel categories, alluvial diagram, dot matrix chart, pictogram chart, and word cloud.

## Overview

Use this skill for containment, composition, scheduling, matrix, and symbolic-count visualizations.

This skill covers:
- Calendar
- Gantt Chart
- Heatmap
- Stem & Leaf Plot
- Tally Chart
- Time Table
- Circle Packing
- Donut Chart
- Dot Matrix Chart
- Nightingale Rose Chart
- Parallel Sets
- Pictogram Chart
- Pie Chart
- Proportional Area Chart
- Sunburst Diagram
- Treemap
- Word Cloud

## Library Priorities

- Prefer `matplotlib` / `seaborn` for heatmaps and schedule-like static figures.
- Prefer `plotly` for Gantt, sunburst, treemap, parallel sets, and circle-packing-like hierarchy displays.
- Use `wordcloud` when available; otherwise fall back to weighted text placement.

## Mandatory Rules

- Choose area encodings only when they remain interpretable.
- Use treemap or sunburst rather than pie or donut when there are many categories.
- Keep matrix labels legible; rotate only when necessary.
- Save all outputs to `results/`.

## Use These References

- `references/README.md` for chart selection
- `references/QUICK_REFERENCE.md` for quick usage guidance

## Script Templates

Use `scripts/generate_hierarchical_viz.py` for reusable templates:

```bash
python scripts/generate_hierarchical_viz.py schedule.csv --chart-type gantt --task-col task --start-col start --end-col end --output results/gantt.png
python scripts/generate_hierarchical_viz.py matrix.csv --chart-type heatmap --output results/heatmap.png
python scripts/generate_hierarchical_viz.py categories.csv --chart-type parallel_sets --dimensions stage treatment outcome --output results/parallel_sets.html
python scripts/generate_hierarchical_viz.py hierarchy.csv --chart-type treemap --path-cols domain family item --value-col value --output results/treemap.html
python scripts/generate_hierarchical_viz.py terms.csv --chart-type word_cloud --text-col term --weight-col score --output results/word_cloud.png
```
