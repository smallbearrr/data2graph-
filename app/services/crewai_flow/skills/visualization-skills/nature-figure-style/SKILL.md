---
name: nature-figure-style
description: Mandatory Nature-style scientific figure contract for this project's visualization workflow. Use for all manuscript, report-ready, bioinformatics, academic, scientific, paper figure, plotting, chart, graph, figure pack, and Chinese 画图/作图/科研绘图/论文图表 tasks to enforce unified publication styling, semantic palettes, and cross-panel color consistency.
---

# Nature Figure Style

Use this skill as the default style contract for project-generated scientific figures. The project plotting backend defaults to Python/matplotlib/seaborn; do not add a Python/R selection gate.

## Required Palette Constants

Every plotting script must define and use one of these constants.

```python
PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral_light": "#CFCECE",
    "neutral_mid": "#767676",
    "neutral_dark": "#4D4D4D",
    "neutral_black": "#272727",
    "gold": "#FFD700",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "magenta": "#EA84DD",
}

PALETTE_NMI_PASTEL = {
    "baseline_dark": "#484878",
    "baseline_mid": "#7884B4",
    "baseline_soft": "#B4C0E4",
    "ours_tiny": "#E4E4F0",
    "ours_base": "#E4CCD8",
    "ours_large": "#F0C0CC",
    "bg_lilac": "#E0E0F0",
    "bg_aqua": "#E0F0F0",
    "bg_peach": "#F0E0D0",
    "neutral_light": "#D8D8D8",
    "neutral_mid": "#A8A8A8",
    "neutral_dark": "#606060",
    "delta_up": "#2E9E44",
    "delta_down": "#E53935",
}
```

## Mapping Rules

- Use `PALETTE_NMI_PASTEL` for dense multi-panel method-family figures and result atlases.
- Use `PALETTE` for simpler single-chart figures and explicit semantic contrasts.
- Main/proposed method maps to blue or ours family.
- Baselines/comparators map to neutral or baseline family.
- Green/red are reserved for improvement, degradation, or signed directional cues.
- The same group, method, class, or condition keeps the same hue family across all panels and output figures.

## Figure Rules

- Keep plot backgrounds white. Use black only inside microscopy, imaging, or volume-rendering plate regions.
- Prefer direct labels when they reduce legend travel and do not overlap data.
- Avoid rainbow categorical palettes, arbitrary saturated colors, and red/green as the only class distinction.
- Use restrained typography and export-ready spacing; no clipped tick labels, legends, or annotations.
- Save reportable artifacts under `results/` and reusable scripts under `scripts/`.

## Critic Rules

Request redraw when a figure:
- does not state or implement `PALETTE` / `PALETTE_NMI_PASTEL`;
- recolors the same entity across panels;
- uses random/saturated/rainbow category colors;
- uses red/green as the only category distinction;
- has severe label overlap, clipped annotations, or a non-publication layout.
