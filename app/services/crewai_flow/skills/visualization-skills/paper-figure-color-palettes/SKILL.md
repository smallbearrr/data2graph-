---
name: paper-figure-color-palettes
description: "Reference library of publication-style color palettes sampled from top-journal paper figures. Use when Codex needs manuscript-ready palette references, SCI or \u9876\u520a\u8bba\u6587\u63d2\u56fe\u914d\u8272, RGB/HEX \u8272\u5361, or help choosing colors for Nature/Science/PNAS-style charts, schematics, and multi-panel figures. Use this skill for palette selection and adaptation; use color-palette for generated shade scales and scientific-visualization for plotting code or full figure construction."
---

# Paper Figure Color Palettes

Use this skill as a reference-first palette library derived from a saved Zhihu article of top-journal figure examples.

## Quick Use

- If the user asks for paper-style colors, top-journal palettes, RGB/HEX color cards, or a better palette for a manuscript figure, start with this skill.
- If the user also needs code, pair the selected palette with `scientific-visualization`.
- If the user wants a generated 50-950 scale or UI tokens from one brand hex, switch to `color-palette`.
- Treat the palette catalog as sampled approximations from saved figures, not as OCR-perfect recovery of the author's annotations.

## Workflow

1. Identify the figure type:
   `categorical comparison`, `time series`, `schematic`, `annotation-heavy review figure`, or `continuous heatmap`.
2. Read `references/usage-guidelines.md` to narrow the palette family.
3. Read `references/palette-catalog.md` and pick 2-3 candidate palettes with the right saturation and accent structure.
4. Adapt conservatively:
   keep `3-5` dominant colors, reserve the warmest or highest-chroma color for emphasis, and keep the lightest tones out of thin data marks.
5. Cite the chosen palette by local ID and source image file when answering.

## Selection Rules

- Prefer palettes with one dark anchor tone for outlines, legends, or labels.
- For bar and line charts, prefer one cool family plus one warm accent over all-saturated rainbow-like sets.
- For biology or systems figures, favor muted greens, teals, ochres, and one restrained warm contrast.
- For review figures or multi-panel summaries, choose lower-saturation sets first.
- Do not reuse this catalog as a sequential heatmap colormap. For continuous data, fall back to `scientific-visualization`.

## Resources

- `references/source-summary.md`: source article metadata, scope, extraction method, and limits.
- `references/palette-catalog.md`: curated palettes with HEX, RGB, source image files, and recommended uses.
- `references/usage-guidelines.md`: rules for mapping palette families to manuscript figure types.
