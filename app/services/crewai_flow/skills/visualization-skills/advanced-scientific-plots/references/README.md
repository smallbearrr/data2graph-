# Advanced Scientific Plots Reference

## Recommended Chart Selection

| Analytical Goal | Preferred Charts |
|---|---|
| Compare groups | Bar, Multi-set Bar, Bullet, Box, Violin |
| Show distributions | Histogram, Density, Violin, Box |
| Show trends over time | Line, Area, Stacked Area, Span, Stream |
| Show uncertainty | Error Bars, Box, Violin, density overlays |
| Show multivariate patterns | Scatter, Bubble, Parallel Coordinates, Radar |
| Show composition | Stacked Bar, Stacked Area, Marimekko |
| Show demographic structure | Population Pyramid |
| Show periodicity or cyclic structure | Spiral Plot, Radial Bar, Radial Column |

## Implementation Notes

- For most scientific papers, start with `matplotlib` / `seaborn`.
- Use `plotly` when the chart is inherently geometric or high-dimensional.
- If the user explicitly asks for a complex chart family, keep that family instead of replacing it with a simpler plot.
- If one figure is too dense, split it into multiple output files in `results/`.

## High-Value Complex Requests

- `Parallel Coordinates Plot` for high-dimensional sample comparison
- `Marimekko Chart` for composition with variable-width categories
- `Spiral Plot` for cyclic temporal data
- `Stream Graph` for flowing stacked temporal composition
- `Bullet Graph` for actual vs target comparisons

