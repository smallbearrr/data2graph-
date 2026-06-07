---
name: financial-market-charts
description: Financial and trading-style chart skill for candlestick charts, OHLC charts, Kagi charts, and point-and-figure charts. Use when the request involves price movement, trading sessions, trend reversals, market structure, or scientific time series that should be visualized with market-chart conventions.
allowed-tools: [Read, Write, Edit, Bash]
license: MIT license
tags: [finance-chart, market-chart, trading-chart, stock-chart, candlestick, candlesticks, ohlc, open-high-low-close, kagi, point-and-figure, point-figure, price-action, trading-view, market-structure, reversal-chart]
---

# Financial Market Charts

## Retrieval Keywords

Trigger this skill on requests like candlestick chart, OHLC chart, open-high-low-close, Kagi chart, point and figure chart, trading chart, stock chart, market chart, price action chart, and reversal chart.

## Overview

Use this skill for requests that require market-style visual encodings rather than generic line charts.

This skill covers:
- Candlestick Chart
- OHLC Chart
- Kagi Chart
- Point & Figure Chart

## Library Priorities

- Prefer `mplfinance` when available.
- Fall back to custom `matplotlib` implementations if optional finance libraries are unavailable.
- Preserve financial chart semantics such as open/high/low/close directionality and reversal logic.

## Mandatory Rules

- Save output to `results/`.
- Keep axes, sessions, and price labels readable.
- Use color choices that clearly separate upward and downward movement.
- Do not replace requested financial charts with plain line charts unless explicitly necessary.

## Use These References

- `references/README.md` for chart selection
- `references/QUICK_REFERENCE.md` for implementation guidance

## Script Templates

Use `scripts/generate_market_charts.py` for reusable templates:

```bash
python scripts/generate_market_charts.py prices.csv --chart-type candlestick --output results/candlestick.png
python scripts/generate_market_charts.py prices.csv --chart-type ohlc --output results/ohlc.png
python scripts/generate_market_charts.py prices.csv --chart-type kagi --close-col close --reversal 2.0 --output results/kagi.png
python scripts/generate_market_charts.py prices.csv --chart-type point_and_figure --close-col close --box-size 1.0 --reversal-boxes 3 --output results/point_figure.png
```
