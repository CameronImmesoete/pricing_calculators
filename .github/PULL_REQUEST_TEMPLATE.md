## Summary

Describe the change, why it is needed, and which calculators, tests, scripts, or docs are updated.

## Linked Plan or State Update

- [ ] Updated `docs/STATE.md` (and a plan under `docs/plans/` for architectural or multi-file changes)
- [ ] Updated `README.md` or relevant `docs/` if CLI flags, outputs, or behavior changed

## Four-Way Checks and Balances

- [ ] **Code**: Strictly typed (`mypy .` passes), linted (`ruff check .` passes), standalone Pyodide-ready (only stdlib, `numpy`, and `matplotlib`)
- [ ] **Tests**: Added or updated focused tests covering formulas, boundary conditions, CLI execution, and plot generation
- [ ] **Docs**: YAML frontmatter preserved on `docs/**/*.md`; prose policy clean
- [ ] **Hygiene**: Zero secrets, zero private paths, zero third-party case brands, zero `LICENSE` file, zero `.github/workflows/*.yml`

## Local Verification Evidence

Paste the output summary of `uv run python scripts/check_all.py`:

```text
uv run python scripts/check_all.py
```
