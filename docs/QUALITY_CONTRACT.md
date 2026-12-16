---
title: Quality Contract
audience: Maintainers and coding agents
last_reviewed: 2026-12-16
review_cadence_days: 90
owner: CameronImmesoete
---

# Quality Contract

This document defines the mechanically enforced engineering, mathematical, and hygiene standards for `pricing_calculators`.

## Verification Gates

`scripts/check_all.py` executes six ordered gates and must exit `0` before any merge:

| Order | Gate | Command / Script | Pass Criterion |
| --- | --- | --- | --- |
| 1 | Static Lint | `ruff check .` | 0 warnings or errors |
| 2 | Static Types | `mypy .` | 0 errors under `strict = true` |
| 3 | Test Suite and Coverage | `pytest --cov=. --cov-fail-under=90` | 100% tests pass, total coverage >= 90% |
| 4 | CLI Smoke Check | Run all 10 root calculators with `--no_plot` | Exit 0, non-empty stdout, 0 stray root PNGs |
| 5 | Repository Policy | `scripts/check_repo_policy.py` | 0 policy findings |
| 6 | Public Leak Scan | `scripts/check_public_leaks.py` | 0 leak findings, 100% PyPI lockfile provenance |

## Calculator Contract

Every root-level `*_calculator.py` module must satisfy:

1. **Runtime Isolation**: Only Python 3.11+ standard library, `numpy`, and `matplotlib` imports. Zero cross-module imports inside the repository.
2. **Pure Core Logic**: Deterministic `calculate_*` functions returning frozen dataclasses, cleanly decoupled from CLI argument parsing and Matplotlib rendering.
3. **Closed-Form Rigor**: Exact analytical formulas or provably unique globally convergent solvers (for example, bracketed root finding for the strictly monotonic logistic bidding FOC and exact IR/IC vertex enumeration for mixed bundling).
4. **Defensive Validation**: Explicit `ValueError` exceptions for `NaN`, `inf`, division-by-zero denominators, negative counts/costs/prices, invalid probability ranges, non-monotonic cumulative shares, and mismatched schedule lengths.
5. **Headless Plotting**: `matplotlib.use("Agg")` initialized before importing `pyplot`, saving `<Name>_Graph.png` at 150 DPI and closing figures via `plt.close(fig)`.

## Testing Taxonomy

- **Analytical unit tests**: Verify exact hand-derived closed-form answers for every calculator.
- **Boundary and error guards**: Verify `NaN`, `inf`, zero-denominator, negative-domain, and ordering violations raise `ValueError`.
- **Economic invariant checks**: Verify Lerner optimality identities, mixed bundling dominance over pure components and pure bundling, 100% surplus capture in homogeneous two-part tariffs, Littlewood monotonicity, complement vs substitute price direction, HHI additivity, and logistic bidding FOC identity.
- **Subprocess CLI tests**: Execute every calculator as a real subprocess with default and custom `--snake_case=value` flags.
- **Headless PNG verification**: Render every chart into `tmp_path` and verify PNG magic bytes and non-zero file size while confirming zero charts land in the repository root.
- **Gate mutation tests**: Prove `check_repo_policy.py` and `check_public_leaks.py` fail when violations are injected into temporary repository copies.

## Governance and Prose Policy

- No `LICENSE` file (All Rights Reserved posture).
- No `.github/workflows/*.yml` files (personal-local verification posture).
- All `docs/**/*.md` files require valid YAML frontmatter (`title`, `audience`, `last_reviewed`, `review_cadence_days`, `owner`).
- All Markdown files across the repository must contain zero em dashes, zero en dashes, zero spaced double hyphens, zero exclamation marks in prose, and zero banned filler words.
