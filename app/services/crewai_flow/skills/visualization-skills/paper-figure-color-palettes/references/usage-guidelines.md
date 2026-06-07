# Usage Guidelines

## Match Palette Family To Figure Type

- Use muted mixed palettes for manuscript figures with dense labels or multiple annotations.
- Use one cool family plus one warm accent for bar charts, line charts, and grouped comparisons.
- Use green and teal dominant palettes for biology, ecology, and systems-style figures.
- Use lower-saturation warm neutrals for review figures, summary schematics, and overview panels.
- Use brighter categorical palettes only when the user truly needs strong separation between `4-6` categories.

## Adapt Conservatively

- Start from `3` colors and expand only if the figure has more groups than that.
- Keep `1` obvious emphasis color. If a palette contains both orange and red, use one for emphasis and demote the other.
- Keep at least `1` dark tone for outlines, connectors, small markers, or legend text.
- Keep the lightest cream or pastel tones for background fills, confidence bands, or large-area shapes instead of thin lines.
- Reuse the same palette across panels in a multi-panel figure instead of restyling each panel independently.

## Safe Defaults

- For a manuscript line or bar chart, choose `4-5` colors max.
- For a schematic, use `2-3` main region colors plus one warm highlight.
- For a figure with one treated or activated condition, reserve the warmest color for that condition.
- For legends on white background, prefer darker midtones over very pale accents.

## Avoid These Failure Modes

- Do not use all high-chroma colors at once just because they are available in the source image.
- Do not assign two low-contrast pastels to adjacent series.
- Do not turn this catalog into a sequential heatmap scale. Use `scientific-visualization` guidance for continuous colormaps.
- Do not claim sampled colors are the exact author-provided RGB or HEX values.
- Do not mix two unrelated palettes in one figure unless the user explicitly wants separate semantic groups.

## Pairing With Other Skills

- Pair with `scientific-visualization` after you pick a palette and need plotting code.
- Switch to `color-palette` when the user wants generated shade ladders, semantic tokens, or UI design-system output from one base hex.
