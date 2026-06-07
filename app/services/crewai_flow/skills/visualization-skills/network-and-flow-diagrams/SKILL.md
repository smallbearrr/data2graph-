---
name: network-and-flow-diagrams
description: Scientific relationship and flow diagram skill for arc diagrams, brainstorm diagrams, flow charts, illustration diagrams, network diagrams, Sankey diagrams, timelines, tree diagrams, and Venn diagrams. Use when the request is about topology, process flow, dependency structure, pathways, or relationships between entities.
allowed-tools: [Read, Write, Edit, Bash]
license: MIT license
tags: [diagram, diagrams, flowchart, flow-chart, process-flow, process-diagram, network-diagram, relationship-graph, dependency-graph, sankey, timeline, roadmap, gantt-like-timeline, tree-diagram, hierarchy-diagram, venn, arc-diagram, brainstorm-diagram, topology, pathway-diagram]
---

# Network and Flow Diagrams

## Retrieval Keywords

Trigger this skill on requests like flow chart, flowchart, Sankey diagram, process flow, network diagram, dependency graph, relationship diagram, pathway diagram, timeline, roadmap, tree diagram, taxonomy tree, and Venn diagram.

## Overview

Use this skill for structure, process, and relationship diagrams rather than numeric distribution plots.

This skill covers:
- Arc Diagram
- Brainstorm Diagram
- Flow Chart
- Illustration Diagram
- Network Diagram
- Sankey Diagram
- Timeline
- Tree Diagram
- Venn Diagram

## Library Priorities

- Prefer `networkx` + `matplotlib` for network, tree, and arc layouts.
- Prefer `plotly.graph_objects` for Sankey diagrams.
- Use `matplotlib-venn` when available for Venn diagrams.
- Use manually controlled layouts for publication-quality flow charts and timelines.

## Mandatory Rules

- Preserve directionality and edge meaning.
- Use visible labels and non-overlapping nodes.
- Use English-only text.
- Save to `results/` and never call `plt.show()`.

## Use These References

- `references/README.md` for selection rules
- `references/QUICK_REFERENCE.md` for common patterns

## Script Templates

Use `scripts/generate_flow_diagrams.py` for reusable templates:

```bash
python scripts/generate_flow_diagrams.py edges.csv --diagram-type sankey --source-col source --target-col target --value-col value --output results/sankey.png
python scripts/generate_flow_diagrams.py edges.csv --diagram-type network --source-col source --target-col target --weight-col weight --output results/network.png
python scripts/generate_flow_diagrams.py hierarchy.csv --diagram-type tree --source-col parent --target-col child --root Root --output results/tree.png
python scripts/generate_flow_diagrams.py timeline.csv --diagram-type timeline --label-col task --start-col start --end-col end --output results/timeline.png
```
