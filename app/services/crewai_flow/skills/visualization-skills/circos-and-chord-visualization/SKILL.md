---
name: circos-and-chord-visualization
description: Circular relationship visualization skill for chord diagrams, non-ribbon chord diagrams, circos plots, chord matrices, arc-style circular links, and flow-map-plus-circos composites. Use when the request focuses on circular layouts, pairwise connectivity, inter-group flow, genomic-style tracks, or dense relationship structure around a ring.
allowed-tools: [Read, Write, Edit, Bash]
license: MIT license
tags: [chord, chord-diagram, chord-matrix, circos, circos-plot, circular-network, circular-layout, ribbon-diagram, non-ribbon-chord, ring-plot, genomic-track, genome-circos, circular-flow, circular-relationship, radial-network]
---

# Circos and Chord Visualization

## Retrieval Keywords

Trigger this skill on requests like chord diagram, circos plot, circular network, circular relationship diagram, ribbon diagram, non-ribbon chord, genomic circos, ring layout, and flow map plus circos.

## Overview

Use this skill when the requested figure is explicitly circular, ring-based, or chord-based.

This skill covers:
- Chord Diagram
- Non-Ribbon Chord Diagram
- Circos Plot
- Chord Matrix
- Arc-style circular connection diagrams
- Flow Map + Circos composites

## Library Priorities

- Use custom `matplotlib` geometry for reliable static publication output.
- Use `plotly` for rapid chord-like approximations.
- Use optional libraries such as `pycirclize` when available for true circos tracks.

## Mandatory Rules

- Make segment ordering explicit and meaningful.
- Scale link widths to actual magnitudes when values exist.
- Keep labels outside the ring when possible.
- Reduce clutter by aggregating weak edges if the graph is too dense.

## Use These References

- `references/README.md` for choosing among circular encodings
- `references/QUICK_REFERENCE.md` for prompt patterns and implementation hints

## Script Templates

Use `scripts/generate_circular_relationships.py` for reusable templates:

```bash
python scripts/generate_circular_relationships.py edges.csv --chart-type chord --source-col source --target-col target --value-col value --output results/chord.png
python scripts/generate_circular_relationships.py edges.csv --chart-type non_ribbon_chord --source-col source --target-col target --value-col value --output results/non_ribbon_chord.png
python scripts/generate_circular_relationships.py edges.csv --chart-type circos --source-col source --target-col target --value-col value --output results/circos.png
```
