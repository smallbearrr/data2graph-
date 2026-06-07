---
name: geospatial-visualization
description: Geographical visualization skill for bubble maps, choropleth maps, connection maps, dot maps, flow maps, and flow-map-plus-circos views. Use when the request includes countries, regions, coordinates, movement between places, spatial intensity, or geographic comparison.
allowed-tools: [Read, Write, Edit, Bash]
license: MIT license
tags: [map, maps, geo, geospatial, geographic, bubble-map, choropleth, choropleth-map, dot-map, connection-map, flow-map, migration-map, origin-destination, route-map, spatial-plot, scatter-geo, geo-network, regional-map]
---

# Geospatial Visualization

## Retrieval Keywords

Trigger this skill on requests like map, geo map, geospatial visualization, bubble map, choropleth map, dot map, connection map, route map, migration map, origin destination flow map, and geographic comparison map.

## Overview

Use this skill when the figure is fundamentally map-based.

This skill covers:
- Bubble Map
- Choropleth Map
- Connection Map
- Dot Map
- Flow Map
- Flow Map + Circos

## Library Priorities

- Prefer `plotly` for quick bubble, choropleth, and connection maps.
- Prefer `geopandas` or `cartopy` for publication-style static geographic figures when available.
- Use `matplotlib` overlays for custom flow maps.
- Use `circos-and-chord-visualization` patterns when combining map and ring-based summaries.

## Mandatory Rules

- Use valid coordinate systems and clearly distinguish geographic base layers from overlays.
- Scale bubbles and flow widths by actual values.
- Keep legends and region labels readable.
- Save outputs to `results/` and keep all text in English.

## Use These References

- `references/README.md` for map selection rules
- `references/QUICK_REFERENCE.md` for common requests

## Script Templates

Use `scripts/generate_geo_viz.py` for reusable templates:

```bash
python scripts/generate_geo_viz.py points.csv --chart-type bubble_map --lat-col lat --lon-col lon --value-col value --text-col label --output results/bubble_map.html
python scripts/generate_geo_viz.py regions.csv --chart-type choropleth_map --location-col iso3 --value-col value --location-mode ISO-3 --output results/choropleth.html
python scripts/generate_geo_viz.py routes.csv --chart-type connection_map --source-lat-col source_lat --source-lon-col source_lon --target-lat-col target_lat --target-lon-col target_lon --value-col value --output results/connection_map.html
python scripts/generate_geo_viz.py routes.csv --chart-type flow_map_circos --source-name-col source --target-name-col target --source-lat-col source_lat --source-lon-col source_lon --target-lat-col target_lat --target-lon-col target_lon --value-col value --output results/flow_map_circos.html
```
