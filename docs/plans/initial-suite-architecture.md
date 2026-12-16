---
title: Initial Pricing Calculators Suite Architecture
audience: Maintainers and coding agents
last_reviewed: 2026-12-16
review_cadence_days: 90
owner: CameronImmesoete
---

# Initial Pricing Calculators Suite Architecture

## Objective

Build a clean-room, agent-first public Python repository (`pricing_calculators`) containing 10 standalone, Pyodide-ready pricing calculators symmetric with `marketing_calculators` and `macroeconomics_calculators`.

## Architectural Decisions

### 1. Flat Root-Level Standalone Modules

Each calculator lives directly at the repository root with zero internal package imports between calculators. This allows single-file loading into browser Pyodide v0.23.4 runtimes while keeping local `uv run python <module>.py` execution direct.

### 2. Minimal Pyodide-Safe Dependency Surface

Runtime dependencies are restricted strictly to `numpy` and `matplotlib` alongside Python 3.11+ standard library modules (`math`, `statistics.NormalDist`, `argparse`, `dataclasses`, `pathlib`). Using `statistics.NormalDist.inv_cdf` avoids any `scipy` dependency for Littlewood's Rule while preserving full double-precision accuracy.

### 3. Exact Solvers Over Approximate Grid Search

- **Mixed Bundling**: Enumerates all exact IR and IC extreme-point price candidates (`p_a`, `p_b`, `p_bundle`) across customer segments so mixed bundling provably dominates pure components and pure bundling.
- **Two-Segment Two-Part Tariff**: Solves exact closed-form critical points and segment-crossing boundaries for `Serve Both` vs `Single Segment Only`.
- **Logistic Competitive Bidding**: Solves the strictly monotonic first-order condition `slope * (b - c) - 1 - exp(-slope * (b - mid)) = 0` via bracketed bisection to `1e-13` relative tolerance.

### 4. Lazy Headless Matplotlib Initialization

Every `plot_*` function sets `matplotlib.use("Agg")` immediately before importing `matplotlib.pyplot`, writes `<Name>_Graph.png` at 150 DPI, and calls `plt.close(fig)`. This keeps `--no_plot` CLI runs fast and prevents GUI backend failures in headless environments.

### 5. Local Six-Gate Governance and Anti-Leak Verification

All verification runs locally through `scripts/check_all.py` (lint, strict typecheck, pytest with 90%+ coverage, 10-calculator CLI smoke check, Markdown/governance policy gate, and secret/clean-room/PyPI provenance leak gate). Mutation tests in `tests/test_gates.py` guard against false-green gate regressions.
