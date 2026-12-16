# Contributing to Pricing Calculators

Thank you for your interest in maintaining high analytical and engineering standards in `pricing_calculators`.

## Merge and Review Policy

- Default branch merges use **squash-only** commits with linear history and automatic branch deletion.
- Every pull request requires review from `@CameronImmesoete` as defined in `.github/CODEOWNERS`.
- Complete every checklist item in `.github/PULL_REQUEST_TEMPLATE.md` before requesting review.

## Local Setup

Requires Python 3.11+ (pinned to 3.12 via `.python-version`) and `uv`:

```bash
uv sync --all-extras
```

## Engineering Standards

1. **Standalone Calculators**: Each root `*_calculator.py` module must run independently in Pyodide v0.23.4 using only Python stdlib, `numpy`, and `matplotlib`.
2. **Typed Pure Functions**: Keep core mathematics in pure `calculate_*` functions returning frozen dataclasses with full `mypy --strict` type annotations.
3. **Domain Validation**: Validate every numeric input for finiteness (`math.isfinite`) and economic domain constraints, raising `ValueError` on invalid inputs.
4. **Headless Charts**: Configure `matplotlib.use("Agg")` before importing `pyplot`, write `<Name>_Graph.png`, and always call `plt.close(fig)`.
5. **Clean-Room Examples**: Use generic, domain-neutral defaults and synthetic datasets. Never copy external case-study brands, proprietary data, or academic course materials.
6. **Documentation and Plans**: Update `README.md`, `docs/STATE.md`, and relevant `docs/plans/*.md` files in the same pull request. Preserve required YAML frontmatter on all `docs/**/*.md` files.

## Verification Gate (Mandatory)

This repository follows a personal-local verification policy without GitHub Actions workflows. Every pull request must pass the complete six-gate check locally:

```bash
uv run python scripts/check_all.py
```

Confirm zero lint issues, zero type errors, at least 90% test coverage, zero policy findings, zero leak findings, and zero untracked `*_Graph.png` files in the repository root.
